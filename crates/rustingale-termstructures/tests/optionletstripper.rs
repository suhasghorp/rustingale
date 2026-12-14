//! Integration tests for CapFloor volatility structures, OptionletStripper1/2,
//! StrippedOptionletAdapter, SpreadedOptionletVolatility, StrippedOptionlet,
//! CapletVarianceCurve, and Send+Sync bounds, ported from
//! `reference/QuantLib/test-suite/optionletstripper.cpp`.

use rustingale_cashflows::{
    BlackCompoundingOvernightIndexedCouponPricer, BlackIborCouponPricer, CashFlow, CashFlows,
    CompoundingOvernightIndexedCouponPricer, Coupon, FloatingRateCoupon, FloatingRateCouponPricer,
    IborLeg, Leg, OvernightIndexedCoupon, OvernightLeg,
};
use rustingale_core::{
    Compounding, Integer, Natural, Quote, Rate, Real, Result, SimpleQuote, Volatility, ql_require,
};
use rustingale_indexes::{Euribor6M, IborIndex, Index, InterestRateIndex, OvernightIndex, Sofr};
use rustingale_math::interpolations::{Extrapolator, Linear};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::inflation::{
    PiecewiseYoYInflationCurve, PiecewiseZeroInflationCurve,
};
use rustingale_termstructures::volatility::capfloor_optionlet::{
    AtmCapLegInfo, CapFloorTermVolCurve, CapFloorTermVolSurface, CapFloorTermVolatilityStructure,
    CapletVarianceCurve, ConstantCapFloorTermVol, OptionletCapProvider, OptionletInfo,
    OptionletStripper, OptionletStripper1, OptionletStripper2, SpreadedOptionletVolatility,
    StrippedOptionlet, StrippedOptionletAdapter, StrippedOptionletBase,
};
use rustingale_termstructures::volatility::inflation_stripper::{
    InterpolatedYoYCapFloorTermPriceSurface, InterpolatedYoYOptionletStripper,
    KInterpolatedYoYOptionletVolatilitySurface, YoYCapFloorTermPriceSurface, YoYOptionletStripper,
};
use rustingale_termstructures::volatility::optionlet_vol_structure::OptionletVolatilityStructure;
use rustingale_termstructures::volatility::vol_term_structure::{
    VolatilityTermStructure, VolatilityType,
};
use rustingale_termstructures::yields::{
    FlatForward, RelinkableYieldTermStructure, YieldTermStructure, ZeroCurve,
};
use rustingale_termstructures::{ConstantOptionletVolatility, TermStructure};
use rustingale_time::calendars::{NullCalendar, Target, UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    TimeUnit,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// Decoupled Providers using rustingale-indexes & rustingale-cashflows
// ---------------------------------------------------------------------------

struct IborCapProvider {
    eval_date: Date,
    ibor_index: Arc<IborIndex>,
    forwarding_ts: Arc<dyn YieldTermStructure>,
    discount_ts: Option<Arc<dyn YieldTermStructure>>,
    version: Option<Arc<AtomicU64>>,
}

impl IborCapProvider {
    fn new(
        eval_date: Date,
        ibor_index: Arc<IborIndex>,
        forwarding_ts: Arc<dyn YieldTermStructure>,
        discount_ts: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            eval_date,
            ibor_index,
            forwarding_ts,
            discount_ts,
            version: None,
        }
    }

    fn with_version(mut self, version: Arc<AtomicU64>) -> Self {
        self.version = Some(version);
        self
    }

    fn make_cap_floor_leg(&self, cap_floor_length: Period, payment_lag: Natural) -> Result<Leg> {
        let adj_eval = self
            .ibor_index
            .fixing_calendar()
            .adjust(self.eval_date, BusinessDayConvention::Following);
        let start_date = self.ibor_index.value_date(adj_eval)?;
        let end_date = start_date.checked_add_period(cap_floor_length)?;
        let schedule = MakeSchedule::new()
            .from(start_date)
            .to(end_date)
            .with_tenor(self.ibor_index.tenor())
            .with_calendar(self.ibor_index.fixing_calendar())
            .with_convention(self.ibor_index.business_day_convention())
            .with_termination_date_convention(self.ibor_index.business_day_convention())
            .backwards()
            .end_of_month(false)
            .build()?;
        let mut leg = IborLeg::new(schedule, Arc::clone(&self.ibor_index))
            .with_notional(1.0)
            .with_payment_day_counter(self.ibor_index.day_counter().clone())
            .with_payment_adjustment(self.ibor_index.business_day_convention())
            .with_payment_lag(payment_lag as Integer)
            .build()?;
        leg.remove(0);
        ql_require!(
            !leg.is_empty(),
            "cap/floor length {cap_floor_length} does not contain any optionlets"
        );
        Ok(leg)
    }

    fn price_ibor_leg(
        &self,
        leg: &Leg,
        is_cap: bool,
        strike: Rate,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
        discount_curve: &dyn YieldTermStructure,
    ) -> Result<Real> {
        let pricer = BlackIborCouponPricer::new(Some(Arc::clone(vol_surface)));
        let settlement = discount_curve.reference_date();
        let mut total = 0.0;
        for cf in leg {
            let pay_date = cf.date();
            if pay_date <= settlement {
                continue;
            }
            let coupon = cf.as_floating_coupon().ok_or_else(|| {
                rustingale_core::QlError::InvalidOperation("expected floating coupon".into())
            })?;
            let opt_rate = if is_cap {
                pricer.caplet_rate(coupon, strike, self.eval_date)?
            } else {
                pricer.floorlet_rate(coupon, strike, self.eval_date)?
            };
            let d = discount_curve.discount(pay_date, false)?;
            total += opt_rate * coupon.accrual_period() * coupon.nominal() * d;
        }
        Ok(total)
    }
}

impl OptionletCapProvider for IborCapProvider {
    fn index_tenor(&self) -> Period {
        self.ibor_index.tenor()
    }

    fn is_overnight_index(&self) -> bool {
        false
    }

    fn state_version(&self) -> u64 {
        self.version
            .as_ref()
            .map_or(0, |v| v.load(Ordering::Relaxed))
    }

    fn optionlet_info(
        &self,
        _optionlet_index: usize,
        cap_floor_length: Period,
        payment_lag: Natural,
    ) -> Result<OptionletInfo> {
        let leg = self.make_cap_floor_leg(cap_floor_length, payment_lag)?;
        let last = leg
            .last()
            .and_then(|cf| cf.as_floating_coupon())
            .ok_or_else(|| rustingale_core::QlError::InvalidOperation("empty Ibor leg".into()))?;
        let fixing_date = last.fixing_date()?;
        let payment_date = last.date();
        let accrual_period = last.accrual_period();
        let atm_rate = last.index_fixing(self.eval_date)?;
        let discount_curve = self.discount_ts.as_deref().unwrap_or(&*self.forwarding_ts);
        let discount_factor = discount_curve.discount(payment_date, false)?;
        Ok(OptionletInfo {
            fixing_date,
            payment_date,
            accrual_period,
            atm_rate,
            discount_factor,
        })
    }

    fn cap_floor_price_constant_vol(
        &self,
        is_cap: bool,
        _optionlet_index: usize,
        cap_floor_length: Period,
        strike: Rate,
        volatility: Volatility,
        vol_type: VolatilityType,
        displacement: Real,
        _vol_reference_date: Date,
        vol_day_counter: &DayCounter,
        payment_lag: Natural,
        use_forwarding_discount: bool,
    ) -> Result<Real> {
        let leg = self.make_cap_floor_leg(cap_floor_length, payment_lag)?;
        let vol_surface: Arc<dyn OptionletVolatilityStructure> =
            Arc::new(ConstantOptionletVolatility::new(
                self.eval_date,
                Calendar::new(NullCalendar::new()),
                BusinessDayConvention::Following,
                volatility,
                vol_day_counter.clone(),
                vol_type,
                displacement,
            ));
        let discount_curve = if use_forwarding_discount {
            &*self.forwarding_ts
        } else {
            self.discount_ts.as_deref().unwrap_or(&*self.forwarding_ts)
        };
        self.price_ibor_leg(&leg, is_cap, strike, &vol_surface, discount_curve)
    }

    fn atm_cap_leg_info(&self, tenor: Period, payment_lag: Natural) -> Result<AtmCapLegInfo> {
        let leg = self.make_cap_floor_leg(tenor, payment_lag)?;
        let mut fixing_dates = Vec::with_capacity(leg.len());
        for cf in &leg {
            let cpn = cf.as_floating_coupon().ok_or_else(|| {
                rustingale_core::QlError::InvalidOperation("expected floating coupon".into())
            })?;
            fixing_dates.push(cpn.fixing_date()?);
        }
        let atm_strike = CashFlows::atm_rate(
            &leg,
            &*self.forwarding_ts,
            false,
            Some(self.forwarding_ts.reference_date()),
            None,
            self.eval_date,
            None,
        )?;
        Ok(AtmCapLegInfo {
            fixing_dates,
            atm_strike,
        })
    }

    fn atm_cap_price_with_vol_surface(
        &self,
        tenor: Period,
        strike: Rate,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
        payment_lag: Natural,
    ) -> Result<Real> {
        let leg = self.make_cap_floor_leg(tenor, payment_lag)?;
        self.price_ibor_leg(&leg, true, strike, vol_surface, &*self.forwarding_ts)
    }
}

struct OvernightCapProvider {
    eval_date: Date,
    surface_ref_date: Date,
    surface_calendar: Calendar,
    surface_bdc: BusinessDayConvention,
    overnight_index: Arc<OvernightIndex>,
    optionlet_frequency: Period,
    forwarding_ts: Arc<dyn YieldTermStructure>,
    discount_ts: Arc<dyn YieldTermStructure>,
    max_cap_floor_tenor: Period,
}

impl OvernightCapProvider {
    fn new(
        eval_date: Date,
        surface: &CapFloorTermVolSurface,
        overnight_index: Arc<OvernightIndex>,
        optionlet_frequency: Period,
        forwarding_ts: Arc<dyn YieldTermStructure>,
        discount_ts: Arc<dyn YieldTermStructure>,
    ) -> Self {
        let max_cap_floor_tenor = *surface
            .option_tenors()
            .last()
            .unwrap_or(&optionlet_frequency);
        Self {
            eval_date,
            surface_ref_date: surface.reference_date(),
            surface_calendar: surface.calendar().clone(),
            surface_bdc: surface.business_day_convention(),
            overnight_index,
            optionlet_frequency,
            forwarding_ts,
            discount_ts,
            max_cap_floor_tenor,
        }
    }

    fn make_overnight_leg(&self, cap_floor_length: Period, payment_lag: Natural) -> Result<Leg> {
        let start_date = self.surface_ref_date;
        let end_date = self.surface_calendar.advance_period(
            start_date,
            cap_floor_length,
            self.surface_bdc,
            false,
        )?;
        let schedule = MakeSchedule::new()
            .from(start_date)
            .to(end_date)
            .with_tenor(self.optionlet_frequency)
            .with_calendar(self.surface_calendar.clone())
            .with_convention(self.surface_bdc)
            .with_termination_date_convention(self.surface_bdc)
            .forwards()
            .end_of_month(false)
            .build()?;
        let pricer = Arc::new(CompoundingOvernightIndexedCouponPricer::new(None, false));
        OvernightLeg::new(schedule, Arc::clone(&self.overnight_index))
            .with_notional(1.0)
            .with_payment_calendar(self.surface_calendar.clone())
            .with_payment_adjustment(self.surface_bdc)
            .with_payment_lag(payment_lag as Integer)
            .with_coupon_pricer(pricer)
            .build(None)
    }

    fn price_overnight_leg(
        &self,
        coupons: &[Arc<dyn rustingale_cashflows::CashFlow>],
        is_cap: bool,
        strike: Rate,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
        discount_curve: &dyn YieldTermStructure,
    ) -> Result<Real> {
        let pricer =
            BlackCompoundingOvernightIndexedCouponPricer::new(Some(Arc::clone(vol_surface)), true);
        let settlement = discount_curve.reference_date();
        let mut total = 0.0;
        for cf in coupons {
            let pay_date = cf.date();
            if pay_date <= settlement {
                continue;
            }
            let coupon = cf.as_floating_coupon().ok_or_else(|| {
                rustingale_core::QlError::InvalidOperation("expected floating coupon".into())
            })?;
            let opt_rate = if is_cap {
                pricer.caplet_rate(coupon, strike, self.eval_date)?
            } else {
                pricer.floorlet_rate(coupon, strike, self.eval_date)?
            };
            let d = discount_curve.discount(pay_date, false)?;
            total += opt_rate * coupon.accrual_period() * coupon.nominal() * d;
        }
        Ok(total)
    }
}

impl OptionletCapProvider for OvernightCapProvider {
    fn index_tenor(&self) -> Period {
        self.optionlet_frequency
    }

    fn is_overnight_index(&self) -> bool {
        true
    }

    fn optionlet_info(
        &self,
        optionlet_index: usize,
        _cap_floor_length: Period,
        payment_lag: Natural,
    ) -> Result<OptionletInfo> {
        let full_leg = self.make_overnight_leg(self.max_cap_floor_tenor, payment_lag)?;
        let cf = full_leg.get(optionlet_index).ok_or_else(|| {
            rustingale_core::QlError::InvalidArgument("optionlet index out of range".into())
        })?;
        let on = cf
            .as_any()
            .downcast_ref::<OvernightIndexedCoupon>()
            .ok_or_else(|| {
                rustingale_core::QlError::InvalidOperation("expected OvernightIndexedCoupon".into())
            })?;
        let fixing_date = on.fixing_date()?;
        let payment_date = on.date();
        let accrual_period = on.accrual_period();
        let atm_rate = on.rate(self.eval_date)?;
        let discount_factor = self.discount_ts.discount(payment_date, false)?;
        Ok(OptionletInfo {
            fixing_date,
            payment_date,
            accrual_period,
            atm_rate,
            discount_factor,
        })
    }

    fn cap_floor_price_constant_vol(
        &self,
        is_cap: bool,
        optionlet_index: usize,
        cap_floor_length: Period,
        strike: Rate,
        volatility: Volatility,
        vol_type: VolatilityType,
        displacement: Real,
        vol_reference_date: Date,
        vol_day_counter: &DayCounter,
        payment_lag: Natural,
        use_forwarding_discount: bool,
    ) -> Result<Real> {
        let vol_surface: Arc<dyn OptionletVolatilityStructure> =
            Arc::new(ConstantOptionletVolatility::new(
                vol_reference_date,
                self.surface_calendar.clone(),
                self.surface_bdc,
                volatility,
                vol_day_counter.clone(),
                vol_type,
                displacement,
            ));
        if use_forwarding_discount {
            let leg = self.make_overnight_leg(cap_floor_length, payment_lag)?;
            self.price_overnight_leg(&leg, is_cap, strike, &vol_surface, &*self.forwarding_ts)
        } else {
            let full_leg = self.make_overnight_leg(self.max_cap_floor_tenor, payment_lag)?;
            ql_require!(
                optionlet_index < full_leg.len(),
                "optionlet index out of range"
            );
            self.price_overnight_leg(
                &full_leg[..=optionlet_index],
                is_cap,
                strike,
                &vol_surface,
                &*self.discount_ts,
            )
        }
    }

    fn atm_cap_leg_info(&self, tenor: Period, payment_lag: Natural) -> Result<AtmCapLegInfo> {
        let leg = self.make_overnight_leg(tenor, payment_lag)?;
        let mut fixing_dates = Vec::with_capacity(leg.len());
        for cf in &leg {
            let cpn = cf.as_floating_coupon().ok_or_else(|| {
                rustingale_core::QlError::InvalidOperation("expected floating coupon".into())
            })?;
            fixing_dates.push(cpn.fixing_date()?);
        }
        let atm_strike = CashFlows::atm_rate(
            &leg,
            &*self.forwarding_ts,
            false,
            Some(self.forwarding_ts.reference_date()),
            None,
            self.eval_date,
            None,
        )?;
        Ok(AtmCapLegInfo {
            fixing_dates,
            atm_strike,
        })
    }

    fn atm_cap_price_with_vol_surface(
        &self,
        tenor: Period,
        strike: Rate,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
        payment_lag: Natural,
    ) -> Result<Real> {
        let leg = self.make_overnight_leg(tenor, payment_lag)?;
        self.price_overnight_leg(&leg, true, strike, vol_surface, &*self.forwarding_ts)
    }
}

// ---------------------------------------------------------------------------
// Shared Fixtures matching CommonVars and CommonVarsON
// ---------------------------------------------------------------------------

struct CommonVars {
    calendar: Calendar,
    day_counter: DayCounter,
    accuracy: Real,
    tolerance: Real,
}

impl CommonVars {
    fn new() -> Self {
        Self {
            calendar: Calendar::new(Target::new()),
            day_counter: DayCounter::new(Actual365Fixed::new()),
            accuracy: 1.0e-6,
            tolerance: 2.5e-8,
        }
    }

    fn flat_yield_curve(&self, eval_date: Date, rate: Rate) -> Arc<dyn YieldTermStructure> {
        Arc::new(
            FlatForward::from_settlement_days(
                eval_date,
                0,
                self.calendar.clone(),
                rate,
                self.day_counter.clone(),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap_or_else(|e| panic!("flat forward failed: {e}")),
        )
    }

    fn real_curves(&self) -> (Arc<dyn YieldTermStructure>, Arc<dyn YieldTermStructure>) {
        let disc_serials = [
            42124, 42129, 42143, 42221, 42254, 42282, 42313, 42345, 42374, 42405, 42465, 42495,
            42587, 42681, 42772, 42860, 43227, 43956, 44321, 44686, 45051, 45418, 45782, 46147,
            46512, 47609, 49436, 51263, 53087, 56739, 60392,
        ];
        let disc_rates = vec![
            -0.00292, -0.00292, -0.001441, -0.00117, -0.001204, -0.001212, -0.001223, -0.001236,
            -0.001221, -0.001238, -0.001262, -0.00125, -0.001256, -0.001233, -0.00118, -0.001108,
            -0.000619, 0.000833, 0.001617, 0.002414, 0.003183, 0.003883, 0.004514, 0.005074,
            0.005606, 0.006856, 0.00813, 0.008709, 0.009136, 0.009601, 0.009384,
        ];
        let disc_dates: Vec<Date> = disc_serials
            .iter()
            .map(|&s| Date::from_serial(s).unwrap_or_else(|e| panic!("bad serial {s}: {e}")))
            .collect();
        let disc = Arc::new(
            ZeroCurve::with_interpolator(
                disc_dates,
                disc_rates,
                self.day_counter.clone(),
                self.calendar.clone(),
                &Linear,
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap_or_else(|e| panic!("disc curve failed: {e}")),
        );

        let fwd_serials = [
            42124, 42313, 42436, 42556, 42618, 42800, 42830, 42860, 43227, 43591, 43956, 44321,
            44686, 45051, 45418, 45782, 46147, 46512, 46878, 47245, 47609, 47973, 48339, 48704,
            49069, 49436, 49800, 50165, 50530, 50895, 51263, 51627, 51991, 52356, 52722, 53087,
            54913, 56739, 60392, 64045,
        ];
        let fwd_rates = vec![
            0.000649, 0.000649, 0.000684, 0.000717, 0.000745, 0.000872, 0.000905, 0.000954,
            0.001532, 0.002319, 0.003147, 0.003949, 0.004743, 0.00551, 0.006198, 0.006798,
            0.007339, 0.007832, 0.008242, 0.008614, 0.008935, 0.009205, 0.009443, 0.009651,
            0.009818, 0.009952, 0.010054, 0.010146, 0.010206, 0.010266, 0.010315, 0.010365,
            0.010416, 0.010468, 0.010519, 0.010571, 0.010757, 0.010806, 0.010423, 0.010217,
        ];
        let fwd_dates: Vec<Date> = fwd_serials
            .iter()
            .map(|&s| Date::from_serial(s).unwrap_or_else(|e| panic!("bad serial {s}: {e}")))
            .collect();
        let fwd = Arc::new(
            ZeroCurve::with_interpolator(
                fwd_dates,
                fwd_rates,
                self.day_counter.clone(),
                self.calendar.clone(),
                &Linear,
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap_or_else(|e| panic!("fwd curve failed: {e}")),
        );
        (disc, fwd)
    }

    fn flat_term_vol_curve(&self, eval_date: Date) -> Arc<CapFloorTermVolCurve> {
        let tenors: Vec<Period> = (1..=10).map(|i| Period::new(i, TimeUnit::Years)).collect();
        let vols = vec![0.18; tenors.len()];
        Arc::new(
            CapFloorTermVolCurve::from_settlement_days(
                eval_date,
                0,
                self.calendar.clone(),
                BusinessDayConvention::Following,
                &tenors,
                &vols,
                self.day_counter.clone(),
            )
            .unwrap_or_else(|e| panic!("flat term vol curve failed: {e}")),
        )
    }

    fn flat_term_vol_surface(
        &self,
        eval_date: Date,
        settlement_days: Natural,
    ) -> (Vec<Period>, Vec<Rate>, Matrix, Arc<CapFloorTermVolSurface>) {
        let tenors: Vec<Period> = (1..=10).map(|i| Period::new(i, TimeUnit::Years)).collect();
        let strikes: Vec<Rate> = (1..=10).map(|j| f64::from(j) / 100.0).collect();
        let term_v = Matrix::from_elem(tenors.len(), strikes.len(), 0.18);
        let surface = Arc::new(
            CapFloorTermVolSurface::from_settlement_days(
                eval_date,
                settlement_days,
                self.calendar.clone(),
                BusinessDayConvention::Following,
                &tenors,
                &strikes,
                &term_v,
                self.day_counter.clone(),
            )
            .unwrap_or_else(|e| panic!("flat term vol surface failed: {e}")),
        );
        (tenors, strikes, term_v, surface)
    }

    fn atm_tenors() -> Vec<Period> {
        vec![
            Period::new(1, TimeUnit::Years),
            Period::new(18, TimeUnit::Months),
            Period::new(2, TimeUnit::Years),
            Period::new(3, TimeUnit::Years),
            Period::new(4, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            Period::new(6, TimeUnit::Years),
            Period::new(7, TimeUnit::Years),
            Period::new(8, TimeUnit::Years),
            Period::new(9, TimeUnit::Years),
            Period::new(10, TimeUnit::Years),
            Period::new(12, TimeUnit::Years),
            Period::new(15, TimeUnit::Years),
            Period::new(20, TimeUnit::Years),
            Period::new(25, TimeUnit::Years),
            Period::new(30, TimeUnit::Years),
        ]
    }

    fn cap_floor_term_vol_curve(&self, eval_date: Date) -> Arc<CapFloorTermVolCurve> {
        let tenors = Self::atm_tenors();
        let atm_term_v = [
            0.090304, 0.12180, 0.13077, 0.14832, 0.15570, 0.15816, 0.15932, 0.16035, 0.15951,
            0.15855, 0.15754, 0.15459, 0.15163, 0.14575, 0.14175, 0.13889,
        ];
        Arc::new(
            CapFloorTermVolCurve::from_settlement_days(
                eval_date,
                0,
                self.calendar.clone(),
                BusinessDayConvention::Following,
                &tenors,
                &atm_term_v,
                self.day_counter.clone(),
            )
            .unwrap_or_else(|e| panic!("atm term vol curve failed: {e}")),
        )
    }

    fn cap_floor_term_vol_surface(
        &self,
        eval_date: Date,
    ) -> (Vec<Period>, Vec<Rate>, Matrix, Arc<CapFloorTermVolSurface>) {
        let tenors = Self::atm_tenors();
        let strikes = vec![
            0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1,
        ];
        #[rustfmt::skip]
        let raw = [
            0.287, 0.274, 0.256, 0.245, 0.227, 0.148, 0.096, 0.09,  0.11,  0.139, 0.166, 0.19,  0.214,
            0.303, 0.258, 0.22,  0.203, 0.19,  0.153, 0.126, 0.118, 0.147, 0.165, 0.18,  0.192, 0.212,
            0.303, 0.257, 0.216, 0.196, 0.182, 0.154, 0.134, 0.127, 0.149, 0.166, 0.18,  0.192, 0.212,
            0.305, 0.266, 0.226, 0.203, 0.19,  0.167, 0.151, 0.144, 0.16,  0.172, 0.183, 0.193, 0.209,
            0.294, 0.261, 0.216, 0.201, 0.19,  0.171, 0.158, 0.151, 0.163, 0.172, 0.181, 0.188, 0.201,
            0.276, 0.248, 0.212, 0.199, 0.189, 0.172, 0.16,  0.155, 0.162, 0.17,  0.177, 0.183, 0.195,
            0.26,  0.237, 0.21,  0.198, 0.188, 0.172, 0.161, 0.156, 0.161, 0.167, 0.173, 0.179, 0.19,
            0.25,  0.231, 0.208, 0.196, 0.187, 0.172, 0.162, 0.156, 0.16,  0.165, 0.17,  0.175, 0.185,
            0.244, 0.226, 0.206, 0.195, 0.186, 0.171, 0.161, 0.156, 0.158, 0.162, 0.166, 0.171, 0.18,
            0.239, 0.222, 0.204, 0.193, 0.185, 0.17,  0.16,  0.155, 0.156, 0.159, 0.163, 0.168, 0.177,
            0.235, 0.219, 0.202, 0.192, 0.183, 0.169, 0.159, 0.154, 0.154, 0.156, 0.16,  0.164, 0.173,
            0.227, 0.212, 0.197, 0.187, 0.179, 0.166, 0.156, 0.151, 0.149, 0.15,  0.153, 0.157, 0.165,
            0.22,  0.206, 0.192, 0.183, 0.175, 0.162, 0.153, 0.147, 0.144, 0.144, 0.147, 0.151, 0.158,
            0.211, 0.197, 0.185, 0.176, 0.168, 0.156, 0.147, 0.142, 0.138, 0.138, 0.14,  0.144, 0.151,
            0.204, 0.192, 0.18,  0.171, 0.164, 0.152, 0.143, 0.138, 0.134, 0.134, 0.137, 0.14,  0.148,
            0.2,   0.187, 0.176, 0.167, 0.16,  0.148, 0.14,  0.135, 0.131, 0.132, 0.135, 0.139, 0.146,
        ];
        let term_v = Matrix::from_row_slice(tenors.len(), strikes.len(), &raw);
        let surface = Arc::new(
            CapFloorTermVolSurface::from_settlement_days(
                eval_date,
                0,
                self.calendar.clone(),
                BusinessDayConvention::Following,
                &tenors,
                &strikes,
                &term_v,
                self.day_counter.clone(),
            )
            .unwrap_or_else(|e| panic!("term vol surface failed: {e}")),
        );
        (tenors, strikes, term_v, surface)
    }

    fn real_cap_floor_term_vol_surface(
        &self,
        eval_date: Date,
    ) -> (Vec<Period>, Vec<Rate>, Matrix, Arc<CapFloorTermVolSurface>) {
        let tenors = Self::atm_tenors();
        let strikes = vec![
            -0.005, -0.0025, -0.00125, 0.0, 0.00125, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05,
            0.1,
        ];
        #[rustfmt::skip]
        let raw_vols: Vec<Real> = vec![
            0.49, 0.39, 0.34, 0.31, 0.34, 0.37, 0.50, 0.75, 0.99, 1.21, 1.64, 2.44, 4.29,
            0.44, 0.36, 0.33, 0.31, 0.33, 0.35, 0.45, 0.65, 0.83, 1.00, 1.32, 1.93, 3.30,
            0.40, 0.35, 0.33, 0.31, 0.33, 0.34, 0.41, 0.55, 0.69, 0.82, 1.08, 1.56, 2.68,
            0.42, 0.39, 0.38, 0.37, 0.38, 0.39, 0.43, 0.54, 0.64, 0.74, 0.94, 1.31, 2.18,
            0.46, 0.43, 0.42, 0.41, 0.42, 0.43, 0.47, 0.56, 0.66, 0.75, 0.93, 1.28, 2.07,
            0.49, 0.47, 0.46, 0.45, 0.46, 0.47, 0.51, 0.59, 0.68, 0.76, 0.93, 1.25, 1.99,
            0.51, 0.49, 0.49, 0.48, 0.49, 0.50, 0.54, 0.62, 0.70, 0.78, 0.94, 1.24, 1.94,
            0.52, 0.51, 0.51, 0.51, 0.52, 0.53, 0.56, 0.63, 0.71, 0.79, 0.94, 1.23, 1.89,
            0.53, 0.52, 0.52, 0.52, 0.53, 0.54, 0.57, 0.65, 0.72, 0.79, 0.94, 1.21, 1.83,
            0.55, 0.54, 0.54, 0.54, 0.55, 0.56, 0.59, 0.66, 0.72, 0.79, 0.91, 1.15, 1.71,
            0.56, 0.56, 0.56, 0.56, 0.57, 0.58, 0.61, 0.67, 0.72, 0.78, 0.89, 1.09, 1.59,
            0.59, 0.58, 0.58, 0.59, 0.59, 0.60, 0.63, 0.68, 0.73, 0.78, 0.86, 1.03, 1.45,
            0.61, 0.61, 0.61, 0.61, 0.62, 0.62, 0.64, 0.69, 0.73, 0.77, 0.85, 1.02, 1.44,
            0.62, 0.62, 0.63, 0.63, 0.64, 0.64, 0.65, 0.69, 0.72, 0.76, 0.82, 0.96, 1.32,
            0.62, 0.63, 0.63, 0.63, 0.65, 0.66, 0.66, 0.68, 0.72, 0.74, 0.80, 0.93, 1.25,
            0.62, 0.62, 0.62, 0.62, 0.66, 0.67, 0.67, 0.67, 0.72, 0.72, 0.78, 0.90, 1.25,
        ]
        .into_iter()
        .map(|v| v / 100.0)
        .collect();
        let term_v = Matrix::from_row_slice(tenors.len(), strikes.len(), &raw_vols);
        let surface = Arc::new(
            CapFloorTermVolSurface::from_settlement_days(
                eval_date,
                0,
                self.calendar.clone(),
                BusinessDayConvention::Following,
                &tenors,
                &strikes,
                &term_v,
                self.day_counter.clone(),
            )
            .unwrap_or_else(|e| panic!("real term vol surface failed: {e}")),
        );
        (tenors, strikes, term_v, surface)
    }
}

struct CommonVarsON {
    today: Date,
    #[expect(dead_code, reason = "kept for parity with C++ CommonVarsON fixture")]
    start_date: Date,
    tenor: Period,
    calendar: Calendar,
    convention: BusinessDayConvention,
    dc: DayCounter,
    sofr_curve: Arc<dyn YieldTermStructure>,
    strikes: Vec<Rate>,
    expiries: Vec<Period>,
}

impl CommonVarsON {
    fn new() -> Self {
        let today = Date::new(15, Month::April, 2025).unwrap_or_else(|e| panic!("{e}"));
        let start_date = Date::new(17, Month::April, 2025).unwrap_or_else(|e| panic!("{e}"));
        let tenor = Period::new(3, TimeUnit::Months);
        let calendar = Calendar::new(UnitedStates::new(UnitedStatesMarket::FederalReserve));
        let convention = BusinessDayConvention::ModifiedFollowing;
        let dc = DayCounter::new(Actual360::new());

        let dates = vec![
            Date::new(15, Month::April, 2025).unwrap_or_else(|e| panic!("{e}")),
            Date::new(16, Month::April, 2025).unwrap_or_else(|e| panic!("{e}")),
            Date::new(28, Month::April, 2025).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::May, 2025).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::July, 2025).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::October, 2025).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::April, 2026).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::April, 2027).unwrap_or_else(|e| panic!("{e}")),
            Date::new(19, Month::April, 2028).unwrap_or_else(|e| panic!("{e}")),
            Date::new(22, Month::April, 2030).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::April, 2032).unwrap_or_else(|e| panic!("{e}")),
            Date::new(19, Month::April, 2035).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::April, 2037).unwrap_or_else(|e| panic!("{e}")),
            Date::new(19, Month::April, 2040).unwrap_or_else(|e| panic!("{e}")),
            Date::new(19, Month::April, 2045).unwrap_or_else(|e| panic!("{e}")),
            Date::new(20, Month::April, 2050).unwrap_or_else(|e| panic!("{e}")),
            Date::new(21, Month::April, 2055).unwrap_or_else(|e| panic!("{e}")),
        ];
        let zero_rates = vec![
            3.039872 / 100.0,
            3.082092 / 100.0,
            3.67902 / 100.0,
            3.791077 / 100.0,
            4.147655 / 100.0,
            4.498917 / 100.0,
            4.688082 / 100.0,
            4.486636 / 100.0,
            4.228873 / 100.0,
            3.949601 / 100.0,
            3.814579 / 100.0,
            3.731412 / 100.0,
            3.718794 / 100.0,
            3.704788 / 100.0,
            3.599069 / 100.0,
            3.401666 / 100.0,
            3.221372 / 100.0,
        ];
        let sofr_curve = Arc::new(
            ZeroCurve::with_interpolator(
                dates,
                zero_rates,
                DayCounter::new(Actual365Fixed::new()),
                calendar.clone(),
                &Linear,
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap_or_else(|e| panic!("sofr curve failed: {e}")),
        );
        let strikes = vec![0.03, 0.035, 0.04];
        let expiries: Vec<Period> = (1..=10).map(|i| Period::new(i, TimeUnit::Years)).collect();
        Self {
            today,
            start_date,
            tenor,
            calendar,
            convention,
            dc,
            sofr_curve,
            strikes,
            expiries,
        }
    }

    fn sofr_surface(&self, flat: bool) -> (Matrix, Arc<CapFloorTermVolSurface>) {
        let mut vols = Matrix::zeros(self.expiries.len(), self.strikes.len());
        let skew_bps = [4.0, 2.0, 0.0];
        for i in 0..vols.rows() {
            for j in 0..vols.columns() {
                vols[(i, j)] = if flat {
                    30.0 / 10000.0
                } else {
                    (25.0 + 1.5 * ((i + 1) as Real) + skew_bps[j]) / 10000.0
                };
            }
        }
        let surface = Arc::new(
            CapFloorTermVolSurface::from_settlement_days(
                self.today,
                2,
                self.calendar.clone(),
                self.convention,
                &self.expiries,
                &self.strikes,
                &vols,
                self.dc.clone(),
            )
            .unwrap_or_else(|e| panic!("sofr surface failed: {e}")),
        );
        (vols, surface)
    }

    fn sofr_index(&self) -> Arc<OvernightIndex> {
        let idx = Sofr::with_forwarding(Some(Arc::clone(&self.sofr_curve))).into_overnight();
        idx.add_fixing(self.today, 3.04 / 100.0, false)
            .unwrap_or_else(|e| panic!("add fixing failed: {e}"));
        Arc::new(idx)
    }
}

fn build_ibor_cap_leg(
    eval_date: Date,
    ibor_index: &Arc<IborIndex>,
    tenor: Period,
    payment_lag: Natural,
    erase_first: bool,
) -> Result<Leg> {
    let adj_eval = ibor_index
        .fixing_calendar()
        .adjust(eval_date, BusinessDayConvention::Following);
    let start_date = ibor_index.value_date(adj_eval)?;
    let end_date = start_date.checked_add_period(tenor)?;
    let schedule = MakeSchedule::new()
        .from(start_date)
        .to(end_date)
        .with_tenor(ibor_index.tenor())
        .with_calendar(ibor_index.fixing_calendar())
        .with_convention(ibor_index.business_day_convention())
        .with_termination_date_convention(ibor_index.business_day_convention())
        .backwards()
        .end_of_month(false)
        .build()?;
    let mut leg = IborLeg::new(schedule, Arc::clone(ibor_index))
        .with_notional(1.0)
        .with_payment_day_counter(ibor_index.day_counter().clone())
        .with_payment_adjustment(ibor_index.business_day_convention())
        .with_payment_lag(payment_lag as Integer)
        .build()?;
    if erase_first {
        leg.remove(0);
    }
    Ok(leg)
}

fn price_ibor_cap_or_floor(
    eval_date: Date,
    leg: &Leg,
    is_cap: bool,
    strike: Rate,
    vol_surface: &Arc<dyn OptionletVolatilityStructure>,
    discount_curve: &dyn YieldTermStructure,
) -> Result<Real> {
    let pricer = BlackIborCouponPricer::new(Some(Arc::clone(vol_surface)));
    let settlement = discount_curve.reference_date();
    let mut total = 0.0;
    for cf in leg {
        let pay_date = cf.date();
        if pay_date <= settlement {
            continue;
        }
        let coupon = cf.as_floating_coupon().ok_or_else(|| {
            rustingale_core::QlError::InvalidOperation("expected floating coupon".into())
        })?;
        let opt_rate = if is_cap {
            pricer.caplet_rate(coupon, strike, eval_date)?
        } else {
            pricer.floorlet_rate(coupon, strike, eval_date)?
        };
        let d = discount_curve.discount(pay_date, false)?;
        total += opt_rate * coupon.accrual_period() * coupon.nominal() * d;
    }
    Ok(total)
}

fn check_ibor_optionlet_stripping(
    flat_vol: bool,
    payment_lag: Natural,
    erase_first_in_reference: bool,
) {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let (tenors, strikes, term_v, surface) = if flat_vol {
        vars.flat_term_vol_surface(eval_date, 0)
    } else {
        vars.cap_floor_term_vol_surface(eval_date)
    };
    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&yts),
        None,
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            payment_lag,
        )
        .unwrap_or_else(|e| panic!("stripper1 failed: {e}")),
    );

    let mut adapter =
        StrippedOptionletAdapter::new(stripper1).unwrap_or_else(|e| panic!("adapter failed: {e}"));
    adapter.enable_extrapolation();
    let stripped_vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);

    for (ti, &tenor) in tenors.iter().enumerate() {
        let leg = build_ibor_cap_leg(
            eval_date,
            &ibor_index,
            tenor,
            payment_lag,
            erase_first_in_reference,
        )
        .unwrap_or_else(|e| panic!("leg build failed: {e}"));
        for (si, &strike) in strikes.iter().enumerate() {
            let price_stripped =
                price_ibor_cap_or_floor(eval_date, &leg, true, strike, &stripped_vol, &*yts)
                    .unwrap_or_else(|e| panic!("stripped price failed: {e}"));

            let const_vol: Arc<dyn OptionletVolatilityStructure> =
                Arc::new(ConstantOptionletVolatility::new(
                    eval_date,
                    Calendar::new(NullCalendar::new()),
                    BusinessDayConvention::Following,
                    term_v[(ti, si)],
                    vars.day_counter.clone(),
                    VolatilityType::ShiftedLognormal,
                    0.0,
                ));
            let price_const =
                price_ibor_cap_or_floor(eval_date, &leg, true, strike, &const_vol, &*yts)
                    .unwrap_or_else(|e| panic!("const price failed: {e}"));
            let error = (price_stripped - price_const).abs();
            assert!(
                error <= vars.tolerance,
                "tenor={tenor}, strike={strike}: stripped={price_stripped}, const={price_const}, error={error}"
            );
        }
    }
}

fn check_sofr_optionlet_stripping(flat_vol: bool, payment_lag: Natural) {
    let vars = CommonVarsON::new();
    let (vols, surface) = vars.sofr_surface(flat_vol);
    let sofr_index = vars.sofr_index();
    let provider = Arc::new(OvernightCapProvider::new(
        vars.today,
        &surface,
        Arc::clone(&sofr_index),
        vars.tenor,
        Arc::clone(&vars.sofr_curve),
        Arc::clone(&vars.sofr_curve),
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            Arc::clone(&surface),
            Arc::clone(&provider) as Arc<dyn OptionletCapProvider>,
            None,
            1.0e-6,
            100,
            VolatilityType::Normal,
            0.0,
            false,
            Some(vars.tenor),
            payment_lag,
        )
        .unwrap_or_else(|e| panic!("sofr stripper1 failed: {e}")),
    );

    let mut adapter = StrippedOptionletAdapter::new(stripper1)
        .unwrap_or_else(|e| panic!("sofr adapter failed: {e}"));
    adapter.enable_extrapolation();
    let stripped_vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);

    let tolerance = 2.5e-8;
    for (ti, &expiry) in vars.expiries.iter().enumerate() {
        let leg = provider
            .make_overnight_leg(expiry, payment_lag)
            .unwrap_or_else(|e| panic!("overnight leg failed: {e}"));
        for (si, &strike) in vars.strikes.iter().enumerate() {
            let stripped_px = provider
                .price_overnight_leg(&leg, true, strike, &stripped_vol, &*vars.sofr_curve)
                .unwrap_or_else(|e| panic!("stripped sofr px failed: {e}"));
            let quoted_vol: Arc<dyn OptionletVolatilityStructure> =
                Arc::new(ConstantOptionletVolatility::new(
                    surface.reference_date(),
                    vars.calendar.clone(),
                    vars.convention,
                    vols[(ti, si)],
                    vars.dc.clone(),
                    VolatilityType::Normal,
                    0.0,
                ));
            let quoted_px = provider
                .price_overnight_leg(&leg, true, strike, &quoted_vol, &*vars.sofr_curve)
                .unwrap_or_else(|e| panic!("quoted sofr px failed: {e}"));
            let error = (quoted_px - stripped_px).abs();
            assert!(
                error <= tolerance,
                "expiry={expiry}, strike={strike}: quoted={quoted_px}, stripped={stripped_px}, error={error}"
            );
        }
    }
}

fn check_ibor_optionlet_stripping_2(payment_lag: Natural) {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let flat_curve = vars.flat_term_vol_curve(eval_date);
    let (tenors, _, _, flat_surface) = vars.flat_term_vol_surface(eval_date, 0);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&yts),
        None,
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            flat_surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            payment_lag,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let stripper2 =
        Arc::new(OptionletStripper2::new(stripper1, flat_curve).unwrap_or_else(|e| panic!("{e}")));

    for spread in stripper2.spreads_vol().unwrap_or_else(|e| panic!("{e}")) {
        assert!(spread.abs() < 1.0e-12, "expected zero spread, got {spread}");
    }

    let mut adapter =
        StrippedOptionletAdapter::new(Arc::clone(&stripper2) as Arc<dyn StrippedOptionletBase>)
            .unwrap_or_else(|e| panic!("{e}"));
    adapter.enable_extrapolation();
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);

    let strikes = stripper2
        .atm_cap_floor_strikes()
        .unwrap_or_else(|e| panic!("{e}"));
    let target_prices = stripper2
        .atm_cap_floor_prices()
        .unwrap_or_else(|e| panic!("{e}"));

    for (i, &tenor) in tenors.iter().enumerate() {
        let leg = build_ibor_cap_leg(eval_date, &ibor_index, tenor, payment_lag, true)
            .unwrap_or_else(|e| panic!("{e}"));
        let px = price_ibor_cap_or_floor(eval_date, &leg, true, strikes[i], &vol, &*yts)
            .unwrap_or_else(|e| panic!("{e}"));
        let error = (px - target_prices[i]).abs();
        assert!(
            error <= vars.tolerance,
            "tenor={tenor}, strike={}, target={}, stripped={px}, error={error}",
            strikes[i],
            target_prices[i]
        );
    }
}

fn check_sofr_optionlet_stripping_2(flat_vol: bool, payment_lag: Natural) {
    let vars = CommonVarsON::new();
    let (vols, surface) = vars.sofr_surface(flat_vol);
    let sofr_index = vars.sofr_index();
    let provider = Arc::new(OvernightCapProvider::new(
        vars.today,
        &surface,
        Arc::clone(&sofr_index),
        vars.tenor,
        Arc::clone(&vars.sofr_curve),
        Arc::clone(&vars.sofr_curve),
    ));

    let atm_vols: Vec<Volatility> = (0..vars.expiries.len())
        .map(|i| {
            let mut v = vols[(i, 1)];
            if !flat_vol {
                v += 0.0001;
            }
            v
        })
        .collect();
    let atm_curve = Arc::new(
        CapFloorTermVolCurve::from_settlement_days(
            vars.today,
            2,
            vars.calendar.clone(),
            vars.convention,
            &vars.expiries,
            &atm_vols,
            vars.dc.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            Arc::clone(&surface),
            Arc::clone(&provider) as Arc<dyn OptionletCapProvider>,
            None,
            1.0e-6,
            100,
            VolatilityType::Normal,
            0.0,
            false,
            Some(vars.tenor),
            payment_lag,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let stripper2 =
        Arc::new(OptionletStripper2::new(stripper1, atm_curve).unwrap_or_else(|e| panic!("{e}")));

    let mut adapter =
        StrippedOptionletAdapter::new(Arc::clone(&stripper2) as Arc<dyn StrippedOptionletBase>)
            .unwrap_or_else(|e| panic!("{e}"));
    adapter.enable_extrapolation();
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);

    let strikes = stripper2
        .atm_cap_floor_strikes()
        .unwrap_or_else(|e| panic!("{e}"));
    let target_prices = stripper2
        .atm_cap_floor_prices()
        .unwrap_or_else(|e| panic!("{e}"));
    let tolerance = 1.0e-6;

    if flat_vol {
        let first_uncovered_smile = stripper2
            .optionlet_strikes(4)
            .unwrap_or_else(|e| panic!("{e}"));
        let contains_1y_atm = first_uncovered_smile
            .iter()
            .any(|&s| (s - strikes[0]).abs() < 1.0e-12);
        assert!(
            !contains_1y_atm,
            "the 1Y SOFR ATM adjustment was applied beyond its final optionlet"
        );
    }

    for (i, &expiry) in vars.expiries.iter().enumerate() {
        let leg = provider
            .make_overnight_leg(expiry, payment_lag)
            .unwrap_or_else(|e| panic!("{e}"));
        let px = provider
            .price_overnight_leg(&leg, true, strikes[i], &vol, &*vars.sofr_curve)
            .unwrap_or_else(|e| panic!("{e}"));
        let error = (px - target_prices[i]).abs();
        assert!(
            error <= tolerance,
            "expiry={expiry}, strike={}, target={}, stripped={px}, error={error}",
            strikes[i],
            target_prices[i]
        );
    }
}

// ---------------------------------------------------------------------------
// 19 Ported QuantLib Test Cases
// ---------------------------------------------------------------------------

#[test]
fn test_flat_term_volatility_stripping_1() {
    check_ibor_optionlet_stripping(true, 0, false);
}

#[test]
fn test_term_volatility_stripping_1() {
    check_ibor_optionlet_stripping(false, 0, false);
}

#[test]
fn test_term_volatility_stripping_normal_vol() {
    let vars = CommonVars::new();
    let eval_date = Date::new(30, Month::April, 2015).unwrap_or_else(|e| panic!("{e}"));
    let (disc, fwd) = vars.real_curves();
    let (tenors, strikes, term_v, surface) = vars.real_cap_floor_term_vol_surface(eval_date);
    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&fwd))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&fwd),
        Some(Arc::clone(&disc)),
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::Normal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let mut adapter = StrippedOptionletAdapter::new(stripper1).unwrap_or_else(|e| panic!("{e}"));
    adapter.enable_extrapolation();
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);

    for (ti, &tenor) in tenors.iter().enumerate() {
        let leg = build_ibor_cap_leg(eval_date, &ibor_index, tenor, 0, false)
            .unwrap_or_else(|e| panic!("{e}"));
        for (si, &strike) in strikes.iter().enumerate() {
            let price_stripped =
                price_ibor_cap_or_floor(eval_date, &leg, true, strike, &vol, &*disc)
                    .unwrap_or_else(|e| panic!("{e}"));
            let const_vol: Arc<dyn OptionletVolatilityStructure> =
                Arc::new(ConstantOptionletVolatility::new(
                    eval_date,
                    Calendar::new(NullCalendar::new()),
                    BusinessDayConvention::Following,
                    term_v[(ti, si)],
                    vars.day_counter.clone(),
                    VolatilityType::Normal,
                    0.0,
                ));
            let price_const =
                price_ibor_cap_or_floor(eval_date, &leg, true, strike, &const_vol, &*disc)
                    .unwrap_or_else(|e| panic!("{e}"));
            let error = (price_stripped - price_const).abs();
            assert!(
                error <= vars.tolerance,
                "tenor={tenor}, strike={strike}: stripped={price_stripped}, const={price_const}, error={error}"
            );
        }
    }
}

#[test]
fn test_term_volatility_stripping_shifted_log_normal_vol() {
    let vars = CommonVars::new();
    let shift = 0.03;
    let eval_date = Date::new(30, Month::April, 2015).unwrap_or_else(|e| panic!("{e}"));
    let (disc, fwd) = vars.real_curves();
    let (tenors, strikes, term_v, surface) = vars.real_cap_floor_term_vol_surface(eval_date);
    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&fwd))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&fwd),
        Some(Arc::clone(&disc)),
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            shift,
            true,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let mut adapter = StrippedOptionletAdapter::new(stripper1).unwrap_or_else(|e| panic!("{e}"));
    adapter.enable_extrapolation();
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);

    for (si, &strike) in strikes.iter().enumerate() {
        for (ti, &tenor) in tenors.iter().enumerate() {
            let leg = build_ibor_cap_leg(eval_date, &ibor_index, tenor, 0, false)
                .unwrap_or_else(|e| panic!("{e}"));
            let price_stripped =
                price_ibor_cap_or_floor(eval_date, &leg, true, strike, &vol, &*disc)
                    .unwrap_or_else(|e| panic!("{e}"));
            let const_vol: Arc<dyn OptionletVolatilityStructure> =
                Arc::new(ConstantOptionletVolatility::new(
                    eval_date,
                    Calendar::new(NullCalendar::new()),
                    BusinessDayConvention::Following,
                    term_v[(ti, si)],
                    vars.day_counter.clone(),
                    VolatilityType::ShiftedLognormal,
                    shift,
                ));
            let price_const =
                price_ibor_cap_or_floor(eval_date, &leg, true, strike, &const_vol, &*disc)
                    .unwrap_or_else(|e| panic!("{e}"));
            let error = (price_stripped - price_const).abs();
            assert!(
                error <= vars.tolerance,
                "tenor={tenor}, strike={strike}: stripped={price_stripped}, const={price_const}, error={error}"
            );
        }
    }
}

#[test]
fn test_flat_term_volatility_stripping_2() {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let flat_curve = vars.flat_term_vol_curve(eval_date);
    let (tenors, strikes, _, flat_surface) = vars.flat_term_vol_surface(eval_date, 0);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&yts),
        None,
    ));
    let stripper1 = Arc::new(
        OptionletStripper1::new(
            flat_surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let mut adapter1 =
        StrippedOptionletAdapter::new(Arc::clone(&stripper1) as Arc<dyn StrippedOptionletBase>)
            .unwrap_or_else(|e| panic!("{e}"));
    adapter1.enable_extrapolation();

    let stripper2 =
        Arc::new(OptionletStripper2::new(stripper1, flat_curve).unwrap_or_else(|e| panic!("{e}")));
    let mut adapter2 = StrippedOptionletAdapter::new(stripper2).unwrap_or_else(|e| panic!("{e}"));
    adapter2.enable_extrapolation();

    for &strike in &strikes {
        for &tenor in &tenors {
            let v1 = adapter1
                .volatility_tenor(tenor, strike, true)
                .unwrap_or_else(|e| panic!("{e}"));
            let v2 = adapter2
                .volatility_tenor(tenor, strike, true)
                .unwrap_or_else(|e| panic!("{e}"));
            let error = (v1 - v2).abs();
            assert!(
                error <= vars.tolerance,
                "tenor={tenor}, strike={strike}: v1={v1}, v2={v2}, error={error}"
            );
        }
    }
}

#[test]
fn test_term_volatility_stripping_2() {
    let vars = CommonVars::new();
    let eval_date = Date::new(30, Month::April, 2015).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let atm_curve = vars.cap_floor_term_vol_curve(eval_date);
    let (tenors, strikes, _, surface) = vars.cap_floor_term_vol_surface(eval_date);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&yts),
        None,
    ));
    let stripper1 = Arc::new(
        OptionletStripper1::new(
            surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let mut adapter1 =
        StrippedOptionletAdapter::new(Arc::clone(&stripper1) as Arc<dyn StrippedOptionletBase>)
            .unwrap_or_else(|e| panic!("{e}"));
    adapter1.enable_extrapolation();

    let stripper2 =
        Arc::new(OptionletStripper2::new(stripper1, atm_curve).unwrap_or_else(|e| panic!("{e}")));
    let mut adapter2 = StrippedOptionletAdapter::new(stripper2).unwrap_or_else(|e| panic!("{e}"));
    adapter2.enable_extrapolation();

    for &strike in &strikes {
        for &tenor in &tenors {
            let v1 = adapter1
                .volatility_tenor(tenor, strike, true)
                .unwrap_or_else(|e| panic!("{e}"));
            let v2 = adapter2
                .volatility_tenor(tenor, strike, true)
                .unwrap_or_else(|e| panic!("{e}"));
            let error = (v1 - v2).abs();
            assert!(
                error <= vars.tolerance,
                "tenor={tenor}, strike={strike}: v1={v1}, v2={v2}, error={error}"
            );
        }
    }
}

#[test]
fn test_switch_strike() {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let (_, _, _, surface) = vars.cap_floor_term_vol_surface(eval_date);

    let relinkable = Arc::new(RelinkableYieldTermStructure::new(
        vars.flat_yield_curve(eval_date, 0.03),
    ));
    let yts: Arc<dyn YieldTermStructure> = Arc::clone(&relinkable) as Arc<dyn YieldTermStructure>;
    let version = Arc::new(AtomicU64::new(0));
    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(
        IborCapProvider::new(eval_date, ibor_index, yts, None).with_version(Arc::clone(&version)),
    );

    let stripper1 = OptionletStripper1::new(
        surface,
        provider,
        None,
        vars.accuracy,
        100,
        VolatilityType::ShiftedLognormal,
        0.0,
        false,
        None,
        0,
    )
    .unwrap_or_else(|e| panic!("{e}"));

    let expected1 = 0.02981223;
    let ss1 = stripper1.switch_strike().unwrap_or_else(|e| panic!("{e}"));
    assert!(
        (ss1 - expected1).abs() <= vars.tolerance,
        "expected switch strike {expected1}, got {ss1}"
    );

    relinkable.link_to(vars.flat_yield_curve(eval_date, 0.05));
    version.fetch_add(1, Ordering::Relaxed);

    let expected2 = 0.0499371;
    let ss2 = stripper1.switch_strike().unwrap_or_else(|e| panic!("{e}"));
    assert!(
        (ss2 - expected2).abs() <= vars.tolerance,
        "expected switch strike {expected2}, got {ss2}"
    );
}

#[test]
fn test_flat_term_volatility_stripping_1_sofr_payment_lag() {
    check_sofr_optionlet_stripping(true, 2);
}

#[test]
fn test_term_volatility_stripping_1_sofr_payment_lag() {
    check_sofr_optionlet_stripping(false, 2);
}

#[test]
fn test_flat_term_volatility_stripping_1_ibor_payment_lag() {
    check_ibor_optionlet_stripping(true, 2, false);
}

#[test]
fn test_term_volatility_stripping_1_ibor_payment_lag() {
    check_ibor_optionlet_stripping(false, 2, false);
}

#[test]
fn test_ibor_reference_date_compatibility() {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let (tenors, strikes, term_v, surface) = vars.flat_term_vol_surface(eval_date, 2);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&yts),
        None,
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            Arc::clone(&surface),
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );

    let cap_floor_prices = stripper1
        .cap_floor_prices()
        .unwrap_or_else(|e| panic!("{e}"));
    let switch_strike = stripper1.switch_strike().unwrap_or_else(|e| panic!("{e}"));
    let mut cap_floor_len = ibor_index.tenor() + ibor_index.tenor();
    for i in 0..cap_floor_prices.rows() {
        let leg = build_ibor_cap_leg(eval_date, &ibor_index, cap_floor_len, 0, false)
            .unwrap_or_else(|e| panic!("{e}"));
        for (j, &strike) in strikes.iter().enumerate() {
            let v = surface
                .volatility_tenor(cap_floor_len, strike, true)
                .unwrap_or_else(|e| panic!("{e}"));
            let legacy_vol: Arc<dyn OptionletVolatilityStructure> =
                Arc::new(ConstantOptionletVolatility::new(
                    eval_date,
                    Calendar::new(NullCalendar::new()),
                    BusinessDayConvention::Following,
                    v,
                    vars.day_counter.clone(),
                    VolatilityType::ShiftedLognormal,
                    0.0,
                ));
            let is_cap = strike >= switch_strike;
            let legacy_px =
                price_ibor_cap_or_floor(eval_date, &leg, is_cap, strike, &legacy_vol, &*yts)
                    .unwrap_or_else(|e| panic!("{e}"));
            assert!(
                (cap_floor_prices[(i, j)] - legacy_px).abs() < 1.0e-12,
                "capFloorPrices mismatch at ({i}, {j})"
            );
        }
        cap_floor_len += ibor_index.tenor();
    }

    let atm_vols = vec![0.18; tenors.len()];
    let atm_curve = Arc::new(
        CapFloorTermVolCurve::from_settlement_days(
            eval_date,
            2,
            vars.calendar.clone(),
            BusinessDayConvention::Following,
            &tenors,
            &atm_vols,
            vars.day_counter.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let stripper2 = OptionletStripper2::new(stripper1, atm_curve).unwrap_or_else(|e| panic!("{e}"));
    let atm_strikes = stripper2
        .atm_cap_floor_strikes()
        .unwrap_or_else(|e| panic!("{e}"));
    let atm_prices = stripper2
        .atm_cap_floor_prices()
        .unwrap_or_else(|e| panic!("{e}"));

    let legacy_vol: Arc<dyn OptionletVolatilityStructure> =
        Arc::new(ConstantOptionletVolatility::new(
            eval_date,
            Calendar::new(NullCalendar::new()),
            BusinessDayConvention::Following,
            term_v[(0, 0)],
            vars.day_counter.clone(),
            VolatilityType::ShiftedLognormal,
            0.0,
        ));
    for (i, &tenor) in tenors.iter().enumerate() {
        let leg = build_ibor_cap_leg(eval_date, &ibor_index, tenor, 0, false)
            .unwrap_or_else(|e| panic!("{e}"));
        let legacy_px =
            price_ibor_cap_or_floor(eval_date, &leg, true, atm_strikes[i], &legacy_vol, &*yts)
                .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            (atm_prices[i] - legacy_px).abs() < 1.0e-12,
            "atmPrices mismatch at {i}"
        );
    }
}

#[test]
fn test_term_volatility_stripping_2_ibor_payment_lag() {
    check_ibor_optionlet_stripping_2(2);
}

#[test]
fn test_flat_term_volatility_stripping_2_sofr_payment_lag() {
    check_sofr_optionlet_stripping_2(true, 2);
}

#[test]
fn test_term_volatility_stripping_2_sofr_payment_lag() {
    check_sofr_optionlet_stripping_2(false, 2);
}

#[test]
fn test_term_volatility_stripping_2_ibor_front_stub() {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let (_, _, _, flat_surface) = vars.flat_term_vol_surface(eval_date, 0);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(
        eval_date,
        Arc::clone(&ibor_index),
        Arc::clone(&yts),
        None,
    ));
    let stripper1 = Arc::new(
        OptionletStripper1::new(
            flat_surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );

    let tenors = [
        Period::new(9, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
    ];
    let atm_vols = [0.19, 0.19];
    let atm_curve = Arc::new(
        CapFloorTermVolCurve::from_settlement_days(
            eval_date,
            0,
            vars.calendar.clone(),
            BusinessDayConvention::Following,
            &tenors,
            &atm_vols,
            vars.day_counter.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let stripper2 =
        Arc::new(OptionletStripper2::new(stripper1, atm_curve).unwrap_or_else(|e| panic!("{e}")));
    let target_prices = stripper2
        .atm_cap_floor_prices()
        .unwrap_or_else(|e| panic!("{e}"));
    for spread in stripper2.spreads_vol().unwrap_or_else(|e| panic!("{e}")) {
        assert!(spread.is_finite());
    }

    let mut adapter =
        StrippedOptionletAdapter::new(Arc::clone(&stripper2) as Arc<dyn StrippedOptionletBase>)
            .unwrap_or_else(|e| panic!("{e}"));
    adapter.enable_extrapolation();
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(adapter);
    let strikes = stripper2
        .atm_cap_floor_strikes()
        .unwrap_or_else(|e| panic!("{e}"));

    let leg = build_ibor_cap_leg(eval_date, &ibor_index, tenors[0], 0, false)
        .unwrap_or_else(|e| panic!("{e}"));
    let px = price_ibor_cap_or_floor(eval_date, &leg, true, strikes[0], &vol, &*yts)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(
        (px - target_prices[0]).abs() < vars.tolerance,
        "front-stub cap price mismatch: {px} vs {}",
        target_prices[0]
    );
}

#[test]
fn test_optionlet_stripper_2_rejects_empty_ibor_cap() {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let (_, _, _, flat_surface) = vars.flat_term_vol_surface(eval_date, 0);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(eval_date, ibor_index, yts, None));
    let stripper1 = Arc::new(
        OptionletStripper1::new(
            flat_surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );

    let tenors = [
        Period::new(6, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
    ];
    let atm_vols = [0.18, 0.18];
    let atm_curve = Arc::new(
        CapFloorTermVolCurve::from_settlement_days(
            eval_date,
            0,
            vars.calendar.clone(),
            BusinessDayConvention::Following,
            &tenors,
            &atm_vols,
            vars.day_counter.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    assert!(
        OptionletStripper2::new(stripper1, atm_curve).is_err(),
        "expected OptionletStripper2 to reject empty 6M Ibor cap"
    );
}

#[test]
fn test_optionlet_stripper_2_tolerates_mismatched_reference_date() {
    let vars = CommonVars::new();
    let eval_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let yts = vars.flat_yield_curve(eval_date, 0.04);
    let (tenors, _, _, flat_surface) = vars.flat_term_vol_surface(eval_date, 0);

    let ibor_index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());
    let provider = Arc::new(IborCapProvider::new(eval_date, ibor_index, yts, None));
    let stripper1 = Arc::new(
        OptionletStripper1::new(
            flat_surface,
            provider,
            None,
            vars.accuracy,
            100,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
            None,
            0,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );

    let atm_vols = vec![0.18; tenors.len()];
    let atm_curve = Arc::new(
        CapFloorTermVolCurve::from_settlement_days(
            eval_date,
            2,
            vars.calendar.clone(),
            BusinessDayConvention::Following,
            &tenors,
            &atm_vols,
            vars.day_counter.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let stripper2 = OptionletStripper2::new(stripper1, atm_curve).unwrap_or_else(|e| panic!("{e}"));
    let prices = stripper2
        .atm_cap_floor_prices()
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(prices.len(), tenors.len());
}

#[test]
fn test_optionlet_stripper_2_adjusts_zero_base_volatility() {
    let vars = CommonVarsON::new();
    let zero_vols = Matrix::zeros(vars.expiries.len(), vars.strikes.len());
    let capfloor_vol = Arc::new(
        CapFloorTermVolSurface::from_settlement_days(
            vars.today,
            2,
            vars.calendar.clone(),
            vars.convention,
            &vars.expiries,
            &vars.strikes,
            &zero_vols,
            vars.dc.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let sofr_index = vars.sofr_index();
    let provider = Arc::new(OvernightCapProvider::new(
        vars.today,
        &capfloor_vol,
        sofr_index,
        vars.tenor,
        Arc::clone(&vars.sofr_curve),
        Arc::clone(&vars.sofr_curve),
    ));

    let stripper1 = Arc::new(
        OptionletStripper1::new(
            capfloor_vol,
            provider,
            None,
            1.0e-6,
            100,
            VolatilityType::Normal,
            0.0,
            true,
            Some(vars.tenor),
            2,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );

    let atm_vols = vec![0.05; vars.expiries.len()];
    let atm_curve = Arc::new(
        CapFloorTermVolCurve::from_settlement_days(
            vars.today,
            2,
            vars.calendar.clone(),
            vars.convention,
            &vars.expiries,
            &atm_vols,
            vars.dc,
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    let stripper2 = OptionletStripper2::new(stripper1, atm_curve).unwrap_or_else(|e| panic!("{e}"));
    let spreads = stripper2.spreads_vol().unwrap_or_else(|e| panic!("{e}"));
    assert!(
        !spreads.is_empty(),
        "expected non-empty spreads from OptionletStripper2"
    );
    for spread in spreads {
        assert!(spread > 0.0, "expected positive spread, got {spread}");
    }
}

// ---------------------------------------------------------------------------
// Additional Coverage & Send + Sync Bounds Test
// ---------------------------------------------------------------------------

#[test]
fn test_capfloor_const_caplet_variance_and_stripped_optionlet() {
    let ref_date = Date::new(28, Month::October, 2013).unwrap_or_else(|e| panic!("{e}"));
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());

    let const_cf = ConstantCapFloorTermVol::new(
        ref_date,
        cal.clone(),
        BusinessDayConvention::Following,
        0.21,
        dc.clone(),
    );
    let v = const_cf
        .volatility_tenor(Period::new(5, TimeUnit::Years), 0.03, false)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!((v - 0.21).abs() < 1.0e-12);

    let dates = [
        Date::new(28, Month::October, 2014).unwrap_or_else(|e| panic!("{e}")),
        Date::new(28, Month::October, 2015).unwrap_or_else(|e| panic!("{e}")),
        Date::new(28, Month::October, 2016).unwrap_or_else(|e| panic!("{e}")),
    ];
    let vols = [0.15, 0.17, 0.19];
    let caplet_var = CapletVarianceCurve::new(
        ref_date,
        &dates,
        &vols,
        dc.clone(),
        VolatilityType::ShiftedLognormal,
        0.0,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(
        (caplet_var
            .volatility(dates[1], 0.04, false)
            .unwrap_or_else(|e| panic!("{e}"))
            - 0.17)
            .abs()
            < 1.0e-12
    );

    let strikes = [0.02, 0.04, 0.06];
    let quotes: Vec<Vec<Arc<dyn Quote>>> = vols
        .iter()
        .map(|&vol| {
            strikes
                .iter()
                .map(|_| Arc::new(SimpleQuote::new(vol)) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    let stripped = Arc::new(
        StrippedOptionlet::new(
            ref_date,
            0,
            cal,
            BusinessDayConvention::Following,
            &dates,
            &strikes,
            quotes,
            dc,
            VolatilityType::ShiftedLognormal,
            0.0,
            vec![0.03, 0.035, 0.04],
        )
        .unwrap_or_else(|e| panic!("{e}")),
    );
    assert_eq!(stripped.optionlet_maturities(), 3);
    let adapter = StrippedOptionletAdapter::new(stripped).unwrap_or_else(|e| panic!("{e}"));
    let smile = adapter
        .smile_section(dates[1], false)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!((smile.volatility(0.04).unwrap_or_else(|e| panic!("{e}")) - 0.17).abs() < 1.0e-12);

    let spreaded = SpreadedOptionletVolatility::new(Arc::new(adapter), 0.01);
    assert!(
        (spreaded
            .volatility(dates[1], 0.04, false)
            .unwrap_or_else(|e| panic!("{e}"))
            - 0.18)
            .abs()
            < 1.0e-12
    );
}

#[test]
fn test_optionlet_inflation_send_sync_bounds() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<ConstantCapFloorTermVol>();
    assert_send_sync::<CapFloorTermVolCurve>();
    assert_send_sync::<CapFloorTermVolSurface>();
    assert_send_sync::<CapletVarianceCurve>();
    assert_send_sync::<StrippedOptionlet>();
    assert_send_sync::<StrippedOptionletAdapter>();
    assert_send_sync::<SpreadedOptionletVolatility>();
    assert_send_sync::<OptionletStripper>();
    assert_send_sync::<OptionletStripper1>();
    assert_send_sync::<OptionletStripper2>();
    assert_send_sync::<Box<dyn CapFloorTermVolatilityStructure>>();
    assert_send_sync::<Box<dyn StrippedOptionletBase>>();
    assert_send_sync::<Box<dyn OptionletCapProvider>>();

    assert_send_sync::<PiecewiseZeroInflationCurve<Linear>>();
    assert_send_sync::<PiecewiseYoYInflationCurve<Linear>>();
    assert_send_sync::<InterpolatedYoYCapFloorTermPriceSurface>();
    assert_send_sync::<InterpolatedYoYOptionletStripper<Linear>>();
    assert_send_sync::<KInterpolatedYoYOptionletVolatilitySurface<Linear>>();
    assert_send_sync::<Box<dyn YoYCapFloorTermPriceSurface>>();
    assert_send_sync::<Box<dyn YoYOptionletStripper>>();
}
