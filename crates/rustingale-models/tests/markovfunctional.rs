#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::approx_constant
)]

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlows, Coupon, FixedRateLeg, FloatingRateCouponPricer, IborCoupon,
    IborLeg, Leg,
};
use rustingale_core::{
    Compounding, Integer, Natural, OptionType, QlError, Quote, Rate, Real, Result, SimpleQuote,
    Spread, Time, Volatility,
};
use rustingale_indexes::swap::EuriborSwapIsdaFixA;
use rustingale_indexes::{Euribor6M, IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_math::interpolations::{Extrapolator, Linear};
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_math::{Array, Matrix};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::calibration::{CalibrationErrorType, calibrate_model};
use rustingale_models::processes::MfStateProcess;
use rustingale_models::shortrate::{
    CapArguments, CapPricer, Gaussian1dCapFloorPricer, Gaussian1dSwaptionPricer, MarkovFunctional,
    MarkovFunctionalAdjustments, MarkovFunctionalSettings, SwapType, SwaptionHelper,
    SwaptionPricer,
};
use rustingale_termstructures::volatility::AtmCapLegInfo;
use rustingale_termstructures::{
    BootstrapHelper, CapFloorTermVolSurface, ConstantOptionletVolatility,
    ConstantSwaptionVolatility, FlatForward, InterpolatedSmileSection, IterativeBootstrap,
    KahaleSmileSection, OptionletCapProvider, OptionletInfo, OptionletStripper1,
    OptionletVolatilityStructure, PiecewiseYieldCurve, SabrSwaptionVolatilityCube, SmileSection,
    SmileSectionUtils, StrippedOptionletAdapter, StrippedOptionletBase, SwaptionAtmStrikeProvider,
    SwaptionVolatilityCube, SwaptionVolatilityMatrix, SwaptionVolatilityStructure, VolatilityType,
    XabrCubeConfig, YieldBootstrapSolver, YieldBootstrapTrait, YieldTermStructure, black_formula,
    black_formula_implied_std_dev, black_formula_vol_derivative,
};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    TimeUnit,
};
use std::sync::{Arc, OnceLock, RwLock};

type Md0MarketBundle = (
    Arc<dyn YieldTermStructure>,
    Arc<dyn SwaptionVolatilityStructure>,
    Arc<SabrSwaptionVolatilityCube>,
    Arc<dyn OptionletVolatilityStructure>,
);

static MD0_MARKET: OnceLock<Md0MarketBundle> = OnceLock::new();

fn cached_md0_market(eval_date: Date) -> Result<Md0MarketBundle> {
    if let Some(bundle) = MD0_MARKET.get() {
        return Ok(bundle.clone());
    }
    let yts = md0_yts(eval_date)?;
    let (swaption_vts, swaption_cube) = md0_swaption_vts(eval_date, &yts)?;
    let optionlet_vts = md0_optionlet_vts(eval_date, &yts)?;
    let bundle = (yts, swaption_vts, swaption_cube, optionlet_vts);
    let _ = MD0_MARKET.set(bundle.clone());
    Ok(bundle)
}

fn assert_send_sync<T: Send + Sync>() {}

fn eval_date_2012() -> Result<Date> {
    Date::new(14, Month::November, 2012)
}

struct DepositHelper {
    quote: Arc<dyn Quote>,
    earliest_date: Date,
    maturity_date: Date,
    day_counter: DayCounter,
}

impl DepositHelper {
    fn new(
        rate: Real,
        eval_date: Date,
        tenor: Period,
        fixing_days: Natural,
        calendar: &Calendar,
    ) -> Result<Self> {
        let earliest_date = calendar.advance(
            eval_date,
            fixing_days as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let maturity_date = calendar.advance_period(
            earliest_date,
            tenor,
            BusinessDayConvention::ModifiedFollowing,
            false,
        )?;
        Ok(Self {
            quote: Arc::new(SimpleQuote::new(rate)),
            earliest_date,
            maturity_date,
            day_counter: DayCounter::new(Actual360::new()),
        })
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for DepositHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let tau = self
            .day_counter
            .year_fraction(self.earliest_date, self.maturity_date);
        Ok(
            (ts.discount(self.earliest_date, false)? / ts.discount(self.maturity_date, false)?
                - 1.0)
                / tau,
        )
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.maturity_date
    }
}

struct FraHelper {
    quote: Arc<dyn Quote>,
    earliest_date: Date,
    maturity_date: Date,
    spanning_time: Real,
}

impl FraHelper {
    fn new(
        rate: Real,
        eval_date: Date,
        months_to_start: Integer,
        months_to_end: Integer,
        calendar: &Calendar,
    ) -> Result<Self> {
        let spot = calendar.advance(
            eval_date,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let earliest_date = calendar.advance_period(
            spot,
            Period::new(months_to_start, TimeUnit::Months),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )?;
        let maturity_date = calendar.advance_period(
            earliest_date,
            Period::new(months_to_end - months_to_start, TimeUnit::Months),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )?;
        let spanning_time =
            DayCounter::new(Actual360::new()).year_fraction(earliest_date, maturity_date);
        Ok(Self {
            quote: Arc::new(SimpleQuote::new(rate)),
            earliest_date,
            maturity_date,
            spanning_time,
        })
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for FraHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        Ok(
            (ts.discount(self.earliest_date, false)? / ts.discount(self.maturity_date, false)?
                - 1.0)
                / self.spanning_time,
        )
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.maturity_date
    }
}

struct LocalSwapHelper {
    quote: Arc<dyn Quote>,
    earliest_date: Date,
    maturity_date: Date,
    fixed_leg: Leg,
    float_leg: Leg,
    float_dc: DayCounter,
}

impl LocalSwapHelper {
    fn new(
        rate: Real,
        eval_date: Date,
        tenor: Period,
        ibor_index: &Arc<IborIndex>,
    ) -> Result<Self> {
        let cal = ibor_index.fixing_calendar();
        let bdc = BusinessDayConvention::ModifiedFollowing;
        let spot = cal.advance(
            eval_date,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let termination = spot.checked_add_period(tenor)?;
        let fixed_sched = MakeSchedule::new()
            .from(spot)
            .to(termination)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_calendar(cal.clone())
            .with_convention(bdc)
            .with_termination_date_convention(bdc)
            .backwards()
            .end_of_month(false)
            .build()?;
        let float_sched = MakeSchedule::new()
            .from(spot)
            .to(termination)
            .with_tenor(ibor_index.tenor())
            .with_calendar(cal)
            .with_convention(bdc)
            .with_termination_date_convention(bdc)
            .backwards()
            .end_of_month(false)
            .build()?;
        let dc = DayCounter::new(Actual360::new());
        let fixed_leg = FixedRateLeg::new(fixed_sched)
            .with_notional(1.0)
            .with_coupon_rate(0.0, dc.clone(), Compounding::Simple, Frequency::Annual)?
            .with_payment_adjustment(bdc)
            .build()?;
        let float_leg = IborLeg::new(float_sched, Arc::clone(ibor_index))
            .with_notional(1.0)
            .with_payment_day_counter(dc.clone())
            .with_payment_adjustment(bdc)
            .build()?;
        let last_float = float_leg
            .last()
            .and_then(|c| c.as_any().downcast_ref::<IborCoupon>())
            .ok_or_else(|| QlError::InvalidOperation("empty swap float leg".into()))?;
        let maturity_date = last_float.fixing_maturity_date()?.max(termination);
        Ok(Self {
            quote: Arc::new(SimpleQuote::new(rate)),
            earliest_date: spot,
            maturity_date,
            fixed_leg,
            float_leg,
            float_dc: dc,
        })
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for LocalSwapHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let mut annuity = 0.0;
        for cf in &self.fixed_leg {
            let c = cf
                .as_coupon()
                .ok_or_else(|| QlError::InvalidOperation("expected fixed coupon".into()))?;
            annuity += c.accrual_period() * ts.discount(cf.date(), false)?;
        }
        let mut float_npv = 0.0;
        for cf in &self.float_leg {
            let fc = cf
                .as_any()
                .downcast_ref::<IborCoupon>()
                .ok_or_else(|| QlError::InvalidOperation("expected IborCoupon".into()))?;
            let val_d = fc.fixing_value_date()?;
            let mat_d = fc.fixing_maturity_date()?;
            let span = self.float_dc.year_fraction(val_d, mat_d);
            let fwd = (ts.discount(val_d, false)? / ts.discount(mat_d, false)? - 1.0) / span;
            float_npv += fwd * fc.accrual_period() * ts.discount(cf.date(), false)?;
        }
        Ok(float_npv / annuity)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.maturity_date
    }
}

struct SwapIndexPairProvider {
    swap_index_base: SwapIndex,
    short_swap_index_base: SwapIndex,
}

impl SwapIndexPairProvider {
    fn pick(&self, swap_tenor: Period) -> SwapIndex {
        if swap_tenor > self.short_swap_index_base.tenor() {
            self.swap_index_base.clone_with_tenor(swap_tenor)
        } else {
            self.short_swap_index_base.clone_with_tenor(swap_tenor)
        }
    }
}

impl SwaptionAtmStrikeProvider for SwapIndexPairProvider {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        self.pick(swap_tenor).forecast_fixing(option_date)
    }

    fn swap_length(&self, option_date: Date, swap_tenor: Period) -> Result<Time> {
        let idx = self.pick(swap_tenor);
        let start = idx.value_date(option_date)?;
        let end = idx.maturity_date(start)?;
        let months = (Real::from(end - start) / 365.25 * 12.0).round();
        Ok(months / 12.0)
    }

    fn short_swap_tenor(&self) -> Period {
        self.short_swap_index_base.tenor()
    }

    fn adjust_option_date(&self, option_date: Date, swap_tenor: Period) -> Date {
        self.pick(swap_tenor)
            .fixing_calendar()
            .adjust(option_date, BusinessDayConvention::Following)
    }
}

struct IborCapProvider {
    eval_date: Date,
    ibor_index: Arc<IborIndex>,
    forwarding_ts: Arc<dyn YieldTermStructure>,
}

impl IborCapProvider {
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
            let coupon = cf
                .as_floating_coupon()
                .ok_or_else(|| QlError::InvalidOperation("expected floating coupon".into()))?;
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
        Ok(leg)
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
        0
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
            .ok_or_else(|| QlError::InvalidOperation("empty Ibor leg".into()))?;
        let fixing_date = last.fixing_date()?;
        let payment_date = last.date();
        let accrual_period = last.accrual_period();
        let atm_rate = last.index_fixing(self.eval_date)?;
        let discount_factor = self.forwarding_ts.discount(payment_date, false)?;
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
        _use_forwarding_discount: bool,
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
        self.price_ibor_leg(&leg, is_cap, strike, &vol_surface, &*self.forwarding_ts)
    }

    fn atm_cap_leg_info(&self, tenor: Period, payment_lag: Natural) -> Result<AtmCapLegInfo> {
        let leg = self.make_cap_floor_leg(tenor, payment_lag)?;
        let mut fixing_dates = Vec::with_capacity(leg.len());
        for cf in &leg {
            let cpn = cf
                .as_floating_coupon()
                .ok_or_else(|| QlError::InvalidOperation("expected floating coupon".into()))?;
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

fn flat_yts(eval_date: Date) -> Result<Arc<dyn YieldTermStructure>> {
    let ff = FlatForward::from_settlement_days(
        eval_date,
        0,
        Calendar::new(Target::new()),
        0.03,
        DayCounter::new(Actual365Fixed::new()),
        Compounding::Continuous,
        Frequency::Annual,
    )?;
    Ok(Arc::new(ff))
}

fn flat_swaption_vts(eval_date: Date) -> Result<Arc<dyn SwaptionVolatilityStructure>> {
    let vol = ConstantSwaptionVolatility::from_settlement_days(
        eval_date,
        0,
        Calendar::new(Target::new()),
        BusinessDayConvention::ModifiedFollowing,
        0.20,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
    )?;
    Ok(Arc::new(vol))
}

fn flat_optionlet_vts(eval_date: Date) -> Result<Arc<dyn OptionletVolatilityStructure>> {
    let vol = ConstantOptionletVolatility::from_settlement_days(
        eval_date,
        0,
        Calendar::new(Target::new()),
        BusinessDayConvention::ModifiedFollowing,
        0.20,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
    )?;
    Ok(Arc::new(vol))
}

#[rustfmt::skip]
const Q6MH: [Real; 60] = [
    0.0001, 0.0001, 0.0001, 0.0003, 0.00055, 0.0009, 0.0014, 0.0019, 0.0025, 0.0031, 0.00325,
    0.00313, 0.0031, 0.00307, 0.00309, 0.00339, 0.00316, 0.00326, 0.00335, 0.00343, 0.00358,
    0.00351, 0.00388, 0.00404, 0.00425, 0.00442, 0.00462, 0.00386, 0.00491, 0.00647, 0.00837,
    0.01033, 0.01218, 0.01382, 0.01527, 0.01654, 0.0177, 0.01872, 0.01959, 0.0203, 0.02088,
    0.02132, 0.02164, 0.02186, 0.02202, 0.02213, 0.02222, 0.02229, 0.02234, 0.02238, 0.02241,
    0.02243, 0.02244, 0.02245, 0.02247, 0.0225, 0.02284, 0.02336, 0.02407, 0.0245,
];

fn md0_yts(eval_date: Date) -> Result<Arc<dyn YieldTermStructure>> {
    let q6mh1 = [
        (1, TimeUnit::Days),
        (1, TimeUnit::Days),
        (1, TimeUnit::Days),
        (1, TimeUnit::Weeks),
        (1, TimeUnit::Months),
        (2, TimeUnit::Months),
        (3, TimeUnit::Months),
        (4, TimeUnit::Months),
        (5, TimeUnit::Months),
        (6, TimeUnit::Months),
    ];
    let swap_tenors: Vec<Period> = [
        7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    ]
    .iter()
    .map(|&m| match m {
        12 => Period::new(1, TimeUnit::Years),
        _ => Period::new(m, TimeUnit::Months),
    })
    .chain((2..=30).map(|y| Period::new(y, TimeUnit::Years)))
    .chain(
        [35, 40, 50, 60]
            .iter()
            .map(|&y| Period::new(y, TimeUnit::Years)),
    )
    .collect();

    let cal = Calendar::new(Target::new());
    let ibor = Arc::new(Euribor6M::new().into_ibor());
    let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    for (i, &(n, u)) in q6mh1.iter().enumerate() {
        let fd = if i < 2 { i as Natural } else { 2 };
        helpers.push(Arc::new(DepositHelper::new(
            Q6MH[i],
            eval_date,
            Period::new(n, u),
            fd,
            &cal,
        )?));
    }
    for i in 0..18 {
        if i + 1 != 6 && i + 1 != 12 && i + 1 != 18 {
            helpers.push(Arc::new(FraHelper::new(
                Q6MH[10 + i],
                eval_date,
                (i + 1) as Integer,
                (i + 7) as Integer,
                &cal,
            )?));
        }
    }
    for (i, &p) in swap_tenors.iter().enumerate() {
        if i + 7 == 12 || i + 7 == 18 || i + 7 >= 24 {
            helpers.push(Arc::new(LocalSwapHelper::new(
                Q6MH[10 + i],
                eval_date,
                p,
                &ibor,
            )?));
        }
    }

    let mut curve = PiecewiseYieldCurve::from_settlement_days(
        eval_date,
        0,
        cal,
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        Vec::new(),
        Vec::new(),
        rustingale_math::interpolations::LogLinear,
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
    )?;
    curve.enable_extrapolation();
    Ok(Arc::new(curve))
}

#[rustfmt::skip]
const Q_SW_ATMH: [Real; 280] = [
    1.81,  0.897, 0.819, 0.692, 0.551, 0.47,  0.416, 0.379, 0.357,
    0.335, 0.283, 0.279, 0.283, 0.287, 1.717, 0.886, 0.79,  0.69,
    0.562, 0.481, 0.425, 0.386, 0.359, 0.339, 0.29,  0.287, 0.292,
    0.296, 1.762, 0.903, 0.804, 0.693, 0.582, 0.5,   0.448, 0.411,
    0.387, 0.365, 0.31,  0.307, 0.312, 0.317, 1.662, 0.882, 0.764,
    0.67,  0.586, 0.513, 0.468, 0.432, 0.408, 0.388, 0.331, 0.325,
    0.33,  0.334, 1.53,  0.854, 0.728, 0.643, 0.565, 0.503, 0.464,
    0.435, 0.415, 0.393, 0.337, 0.33,  0.333, 0.338, 1.344, 0.786,
    0.683, 0.609, 0.54,  0.488, 0.453, 0.429, 0.411, 0.39,  0.335,
    0.329, 0.332, 0.336, 1.1,   0.711, 0.617, 0.548, 0.497, 0.456,
    0.43,  0.408, 0.392, 0.374, 0.328, 0.323, 0.326, 0.33,  0.956,
    0.638, 0.553, 0.496, 0.459, 0.427, 0.403, 0.385, 0.371, 0.359,
    0.321, 0.318, 0.323, 0.327, 0.671, 0.505, 0.45,  0.42,  0.397,
    0.375, 0.36,  0.347, 0.337, 0.329, 0.305, 0.303, 0.309, 0.313,
    0.497, 0.406, 0.378, 0.36,  0.348, 0.334, 0.323, 0.315, 0.309,
    0.304, 0.289, 0.289, 0.294, 0.297, 0.404, 0.352, 0.334, 0.322,
    0.313, 0.304, 0.296, 0.291, 0.288, 0.286, 0.278, 0.277, 0.281,
    0.282, 0.345, 0.312, 0.302, 0.294, 0.286, 0.28,  0.276, 0.274,
    0.273, 0.273, 0.267, 0.265, 0.268, 0.269, 0.305, 0.285, 0.277,
    0.271, 0.266, 0.262, 0.26,  0.259, 0.26,  0.262, 0.259, 0.256,
    0.257, 0.256, 0.282, 0.265, 0.259, 0.254, 0.251, 0.25,  0.25,
    0.251, 0.253, 0.256, 0.253, 0.25,  0.249, 0.246, 0.263, 0.248,
    0.244, 0.241, 0.24,  0.24,  0.242, 0.245, 0.249, 0.252, 0.249,
    0.245, 0.243, 0.238, 0.242, 0.234, 0.232, 0.232, 0.233, 0.235,
    0.239, 0.243, 0.247, 0.249, 0.246, 0.242, 0.237, 0.231, 0.233,
    0.234, 0.241, 0.246, 0.249, 0.253, 0.257, 0.261, 0.263, 0.264,
    0.251, 0.236, 0.222, 0.214, 0.262, 0.26,  0.262, 0.263, 0.263,
    0.266, 0.268, 0.269, 0.269, 0.265, 0.237, 0.214, 0.202, 0.196,
    0.26,  0.26,  0.261, 0.261, 0.258, 0.255, 0.252, 0.248, 0.245,
    0.24,  0.207, 0.187, 0.182, 0.176, 0.236, 0.223, 0.221, 0.218,
    0.214, 0.21,  0.207, 0.204, 0.202, 0.2,   0.175, 0.167, 0.163,
    0.158,
];

#[rustfmt::skip]
const Q_SW_SMILEH: [Real; 270] = [
    2.2562,  2.2562,  2.2562,  0.1851,  0.0,     -0.0389, -0.0507, -0.0571, -0.06,
    14.9619, 14.9619, 0.1249,  0.0328,  0.0,     -0.0075, -0.005,  0.0078,  0.0328,
    0.2296,  0.2296,  0.0717,  0.0267,  0.0,     -0.0115, -0.0126, -0.0002, 0.0345,
    0.6665,  0.1607,  0.0593,  0.0245,  0.0,     -0.0145, -0.0204, -0.0164, 0.0102,
    0.6509,  0.1649,  0.0632,  0.027,   0.0,     -0.018,  -0.0278, -0.0303, -0.0105,
    0.6303,  0.6303,  0.6303,  0.1169,  0.0,     -0.0469, -0.0699, -0.091,  -0.1065,
    0.4437,  0.4437,  0.0944,  0.0348,  0.0,     -0.0206, -0.0327, -0.0439, -0.0472,
    2.1557,  0.1501,  0.0531,  0.0225,  0.0,     -0.0161, -0.0272, -0.0391, -0.0429,
    0.4365,  0.1077,  0.0414,  0.0181,  0.0,     -0.0137, -0.0237, -0.0354, -0.0401,
    0.4415,  0.1117,  0.0437,  0.0193,  0.0,     -0.015,  -0.0264, -0.0407, -0.0491,
    0.4301,  0.0776,  0.0283,  0.0122,  0.0,     -0.0094, -0.0165, -0.0262, -0.035,
    0.2496,  0.0637,  0.0246,  0.0109,  0.0,     -0.0086, -0.0153, -0.0247, -0.0334,
    0.1912,  0.0569,  0.023,   0.0104,  0.0,     -0.0085, -0.0155, -0.0256, -0.0361,
    0.2095,  0.06,    0.0239,  0.0107,  0.0,     -0.0087, -0.0156, -0.0254, -0.0348,
    0.2357,  0.0669,  0.0267,  0.012,   0.0,     -0.0097, -0.0174, -0.0282, -0.0383,
    0.1291,  0.0397,  0.0158,  0.007,   0.0,     -0.0056, -0.01,   -0.0158, -0.0203,
    0.1281,  0.0397,  0.0159,  0.0071,  0.0,     -0.0057, -0.0102, -0.0164, -0.0215,
    0.1547,  0.0468,  0.0189,  0.0085,  0.0,     -0.0069, -0.0125, -0.0205, -0.0283,
    0.1851,  0.0522,  0.0208,  0.0093,  0.0,     -0.0075, -0.0135, -0.0221, -0.0304,
    0.1782,  0.0506,  0.02,    0.0089,  0.0,     -0.0071, -0.0128, -0.0206, -0.0276,
    0.2665,  0.0654,  0.0255,  0.0113,  0.0,     -0.0091, -0.0163, -0.0265, -0.0367,
    0.2873,  0.0686,  0.0269,  0.0121,  0.0,     -0.0098, -0.0179, -0.0298, -0.043,
    0.2993,  0.0688,  0.0273,  0.0123,  0.0,     -0.0103, -0.0189, -0.0324, -0.0494,
    0.1869,  0.0501,  0.0202,  0.0091,  0.0,     -0.0076, -0.014,  -0.0239, -0.0358,
    0.1573,  0.0441,  0.0178,  0.008,   0.0,     -0.0066, -0.0121, -0.0202, -0.0294,
    0.196,   0.0525,  0.0204,  0.009,   0.0,     -0.0071, -0.0125, -0.0197, -0.0253,
    0.1795,  0.0497,  0.0197,  0.0088,  0.0,     -0.0071, -0.0128, -0.0208, -0.0286,
    0.1401,  0.0415,  0.0171,  0.0078,  0.0,     -0.0066, -0.0122, -0.0209, -0.0318,
    0.112,   0.0344,  0.0142,  0.0065,  0.0,     -0.0055, -0.01,   -0.0171, -0.0256,
    0.1077,  0.0328,  0.0134,  0.0061,  0.0,     -0.005,  -0.0091, -0.0152, -0.0216,
];

fn build_md0_atm_vol(eval_date: Date) -> Result<Arc<dyn SwaptionVolatilityStructure>> {
    let option_tenors: Vec<Period> = [
        (1, TimeUnit::Months),
        (2, TimeUnit::Months),
        (3, TimeUnit::Months),
        (6, TimeUnit::Months),
        (9, TimeUnit::Months),
        (1, TimeUnit::Years),
        (18, TimeUnit::Months),
        (2, TimeUnit::Years),
        (3, TimeUnit::Years),
        (4, TimeUnit::Years),
        (5, TimeUnit::Years),
        (6, TimeUnit::Years),
        (7, TimeUnit::Years),
        (8, TimeUnit::Years),
        (9, TimeUnit::Years),
        (10, TimeUnit::Years),
        (15, TimeUnit::Years),
        (20, TimeUnit::Years),
        (25, TimeUnit::Years),
        (30, TimeUnit::Years),
    ]
    .iter()
    .map(|&(n, u)| Period::new(n, u))
    .collect();
    let swap_tenors: Vec<Period> = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30]
        .iter()
        .map(|&y| Period::new(y, TimeUnit::Years))
        .collect();
    let atm_quotes: Vec<Vec<Arc<dyn Quote>>> = (0..20)
        .map(|i| {
            (0..14)
                .map(|j| Arc::new(SimpleQuote::new(Q_SW_ATMH[i * 14 + j])) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    Ok(Arc::new(
        SwaptionVolatilityMatrix::from_eval_date_with_quotes(
            eval_date,
            Calendar::new(Target::new()),
            BusinessDayConvention::ModifiedFollowing,
            &option_tenors,
            &swap_tenors,
            atm_quotes,
            DayCounter::new(Actual365Fixed::new()),
            false,
            VolatilityType::ShiftedLognormal,
            None,
        )?,
    ))
}

fn md0_swaption_vts(
    eval_date: Date,
    yts: &Arc<dyn YieldTermStructure>,
) -> Result<(
    Arc<dyn SwaptionVolatilityStructure>,
    Arc<SabrSwaptionVolatilityCube>,
)> {
    let swaption_vol_atm = build_md0_atm_vol(eval_date)?;
    let option_tenors_smile = [
        Period::new(3, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
        Period::new(5, TimeUnit::Years),
        Period::new(10, TimeUnit::Years),
        Period::new(20, TimeUnit::Years),
        Period::new(30, TimeUnit::Years),
    ];
    let swap_tenors_smile = [
        Period::new(2, TimeUnit::Years),
        Period::new(5, TimeUnit::Years),
        Period::new(10, TimeUnit::Years),
        Period::new(20, TimeUnit::Years),
        Period::new(30, TimeUnit::Years),
    ];
    let strike_spreads: [Spread; 9] = [
        -0.02, -0.01, -0.0050, -0.0025, 0.0, 0.0025, 0.0050, 0.01, 0.02,
    ];
    let vol_spreads: Vec<Vec<Arc<dyn Quote>>> = (0..30)
        .map(|i| {
            (0..9)
                .map(|j| Arc::new(SimpleQuote::new(Q_SW_SMILEH[i * 9 + j])) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    let parameter_guess: Vec<Vec<Arc<dyn Quote>>> = (0..30)
        .map(|_| {
            [0.01, 0.2, 0.8, -0.2]
                .iter()
                .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    let swap_index = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(30, TimeUnit::Years),
        Some(Arc::clone(yts)),
    )?
    .into_swap_index();
    let short_swap_index = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(1, TimeUnit::Years),
        Some(Arc::clone(yts)),
    )?
    .into_swap_index();
    let provider: Arc<dyn SwaptionAtmStrikeProvider> = Arc::new(SwapIndexPairProvider {
        swap_index_base: swap_index,
        short_swap_index_base: short_swap_index,
    });
    let mut cube = SabrSwaptionVolatilityCube::with_config(
        swaption_vol_atm,
        &option_tenors_smile,
        &swap_tenors_smile,
        &strike_spreads,
        vol_spreads,
        provider,
        true,
        parameter_guess,
        vec![false, false, false, false],
        true,
        XabrCubeConfig {
            end_criteria: Some(EndCriteria::new(50_000, Some(250), 1e-6, 1e-6, Some(1e-6))?),
            max_error_tolerance: Some(0.0050),
            ..XabrCubeConfig::default()
        },
    )?;
    cube.enable_extrapolation();
    let arc_cube = Arc::new(cube);
    Ok((
        Arc::clone(&arc_cube) as Arc<dyn SwaptionVolatilityStructure>,
        arc_cube,
    ))
}

#[rustfmt::skip]
const CAP_VOLS_BY_STRIKE: [[Real; 16]; 12] = [
    [1.3378, 1.3032, 1.2514, 1.081, 1.019, 0.961, 0.907, 0.862, 0.822, 0.788, 0.758, 0.709, 0.66, 0.619, 0.597, 0.579],
    [1.1882, 1.1057, 0.9823, 0.879, 0.828, 0.779, 0.736, 0.7,   0.67,  0.644, 0.621, 0.582, 0.544, 0.513, 0.496, 0.482],
    [1.1646, 1.0356, 0.857,  0.742, 0.682, 0.626, 0.585, 0.553, 0.527, 0.506, 0.488, 0.459, 0.43,  0.408, 0.396, 0.386],
    [1.1932, 1.0364, 0.8291, 0.691, 0.618, 0.553, 0.509, 0.477, 0.452, 0.433, 0.417, 0.391, 0.367, 0.35,  0.342, 0.335],
    [1.2233, 1.0489, 0.8268, 0.666, 0.582, 0.51,  0.463, 0.43,  0.405, 0.387, 0.372, 0.348, 0.326, 0.312, 0.306, 0.301],
    [1.2369, 1.0555, 0.8283, 0.659, 0.57,  0.495, 0.447, 0.414, 0.388, 0.37,  0.355, 0.331, 0.31,  0.298, 0.293, 0.289],
    [1.2498, 1.0622, 0.8307, 0.653, 0.56,  0.483, 0.434, 0.4,   0.374, 0.356, 0.341, 0.318, 0.297, 0.286, 0.282, 0.279],
    [1.2719, 1.0747, 0.8368, 0.646, 0.546, 0.465, 0.415, 0.38,  0.353, 0.335, 0.32,  0.296, 0.277, 0.268, 0.265, 0.263],
    [1.2905, 1.0858, 0.8438, 0.643, 0.536, 0.453, 0.403, 0.367, 0.339, 0.32,  0.305, 0.281, 0.262, 0.255, 0.254, 0.252],
    [1.3063, 1.0953, 0.8508, 0.642, 0.53,  0.445, 0.395, 0.358, 0.329, 0.31,  0.294, 0.271, 0.252, 0.246, 0.246, 0.244],
    [1.332,  1.1108, 0.8631, 0.642, 0.521, 0.436, 0.386, 0.348, 0.319, 0.298, 0.282, 0.258, 0.24,  0.237, 0.237, 0.236],
    [1.3513, 1.1226, 0.8732, 0.645, 0.517, 0.43,  0.381, 0.344, 0.314, 0.293, 0.277, 0.252, 0.235, 0.233, 0.234, 0.233],
];

fn md0_optionlet_vts(
    eval_date: Date,
    yts: &Arc<dyn YieldTermStructure>,
) -> Result<Arc<dyn OptionletVolatilityStructure>> {
    let option_tenors = [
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
    ];
    let strikes = [
        0.0025, 0.0050, 0.0100, 0.0150, 0.0200, 0.0225, 0.0250, 0.0300, 0.0350, 0.0400, 0.0500,
        0.0600,
    ];
    let mut vols = Matrix::zeros(16, 12);
    for (i, row) in CAP_VOLS_BY_STRIKE.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            vols[(j, i)] = v;
        }
    }
    let surface = Arc::new(CapFloorTermVolSurface::from_settlement_days(
        eval_date,
        0,
        Calendar::new(Target::new()),
        BusinessDayConvention::ModifiedFollowing,
        &option_tenors,
        &strikes,
        &vols,
        DayCounter::new(Actual365Fixed::new()),
    )?);
    let ibor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(yts))).into_ibor());
    let provider: Arc<dyn OptionletCapProvider> = Arc::new(IborCapProvider {
        eval_date,
        ibor_index: ibor,
        forwarding_ts: Arc::clone(yts),
    });
    let stripper = Arc::new(OptionletStripper1::new(
        surface,
        provider,
        None,
        1e-6,
        100,
        VolatilityType::ShiftedLognormal,
        0.0,
        false,
        None,
        0,
    )?);
    let mut adapter = StrippedOptionletAdapter::new(stripper as Arc<dyn StrippedOptionletBase>)?;
    adapter.enable_extrapolation();
    Ok(Arc::new(adapter))
}

fn expiries_cal_basket_1(eval_date: Date) -> Result<Vec<Date>> {
    let cal = Calendar::new(Target::new());
    (1..=5)
        .map(|y| {
            cal.advance(
                eval_date,
                y,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
        })
        .collect()
}

fn tenors_cal_basket_1() -> Vec<Period> {
    vec![Period::new(10, TimeUnit::Years); 5]
}

fn expiries_cal_basket_2(eval_date: Date) -> Result<Vec<Date>> {
    let cal = Calendar::new(Target::new());
    (1..=10)
        .map(|k| {
            cal.advance(
                eval_date,
                k * 6,
                TimeUnit::Months,
                BusinessDayConvention::Following,
                false,
            )
        })
        .collect()
}

fn expiries_cal_basket_3(eval_date: Date) -> Result<Vec<Date>> {
    let cal = Calendar::new(Target::new());
    (1..=9)
        .map(|y| {
            cal.advance(
                eval_date,
                y,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
        })
        .collect()
}

fn tenors_cal_basket_3() -> Vec<Period> {
    (1..=9)
        .rev()
        .map(|y| Period::new(y, TimeUnit::Years))
        .collect()
}

fn implied_std_devs(atm: Real, strikes: &[Real], prices: &[Real]) -> Result<Vec<Real>> {
    strikes
        .iter()
        .zip(prices.iter())
        .map(|(&k, &p)| {
            black_formula_implied_std_dev(
                OptionType::Call,
                k,
                atm,
                p,
                1.0,
                0.0,
                Some(0.2),
                1e-8,
                1000,
            )
        })
        .collect()
}

fn build_vanilla_swap_legs(
    tenor: Period,
    fixed_rate: Rate,
    effective_date: Date,
    ibor: &Arc<IborIndex>,
) -> Result<(Leg, Leg)> {
    let cal = ibor.fixing_calendar();
    let bdc = ibor.business_day_convention();
    let termination = effective_date.checked_add_period(tenor)?;
    let fixed_sched = MakeSchedule::new()
        .from(effective_date)
        .to(termination)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal.clone())
        .with_convention(bdc)
        .with_termination_date_convention(bdc)
        .backwards()
        .end_of_month(false)
        .build()?;
    let float_sched = MakeSchedule::new()
        .from(effective_date)
        .to(termination)
        .with_tenor(ibor.tenor())
        .with_calendar(cal)
        .with_convention(bdc)
        .with_termination_date_convention(bdc)
        .backwards()
        .end_of_month(false)
        .build()?;
    let fixed_leg = FixedRateLeg::new(fixed_sched)
        .with_notional(1.0)
        .with_coupon_rate(
            fixed_rate,
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .with_payment_adjustment(bdc)
        .build()?;
    let float_leg = IborLeg::new(float_sched, Arc::clone(ibor))
        .with_notional(1.0)
        .with_payment_day_counter(ibor.day_counter().clone())
        .with_payment_adjustment(bdc)
        .build()?;
    Ok((fixed_leg, float_leg))
}

fn black_swaption_price_and_vega(
    opt_type: OptionType,
    strike: Rate,
    expiry: Date,
    tenor: Period,
    effective_date: Date,
    ibor: &Arc<IborIndex>,
    yts: &Arc<dyn YieldTermStructure>,
    vol_vts: &Arc<dyn SwaptionVolatilityStructure>,
) -> Result<(Real, Real)> {
    let eval_date = yts.reference_date();
    let (fixed_leg, float_leg) = build_vanilla_swap_legs(tenor, 0.0, effective_date, ibor)?;
    let float_npv = CashFlows::npv(&float_leg, yts.as_ref(), false, None, None, eval_date)?;
    let (_, fixed_bps) = CashFlows::npvbps(&fixed_leg, yts.as_ref(), false, None, None, eval_date)?;
    let annuity = fixed_bps / 1.0e-4;
    let atm_fwd = float_npv / annuity;
    let swap_len = vol_vts.swap_length(tenor)?;
    let variance = vol_vts.black_variance_date_length(expiry, swap_len, strike, true)?;
    let std_dev = variance.sqrt();
    let shift = vol_vts.shift_impl(vol_vts.time_from_reference(expiry), swap_len)?;
    let t = vol_vts.time_from_reference(expiry);
    let price = black_formula(opt_type, strike, atm_fwd, std_dev, annuity, shift)?;
    let vega = black_formula_vol_derivative(strike, atm_fwd, std_dev, t, annuity, shift)?;
    Ok((price, vega))
}

fn build_cap_floor_leg(eval_date: Date, tenor: Period, ibor: &Arc<IborIndex>) -> Result<Leg> {
    let cal = ibor.fixing_calendar();
    let bdc = ibor.business_day_convention();
    let adj_eval = cal.adjust(eval_date, BusinessDayConvention::Following);
    let start_date = ibor.value_date(adj_eval)?;
    let end_date = start_date.checked_add_period(tenor)?;
    let sched = MakeSchedule::new()
        .from(start_date)
        .to(end_date)
        .with_tenor(ibor.tenor())
        .with_calendar(cal)
        .with_convention(bdc)
        .with_termination_date_convention(bdc)
        .backwards()
        .end_of_month(false)
        .build()?;
    let mut leg = IborLeg::new(sched, Arc::clone(ibor))
        .with_notional(1.0)
        .with_payment_day_counter(ibor.day_counter().clone())
        .with_payment_adjustment(bdc)
        .build()?;
    if !leg.is_empty() {
        leg.remove(0);
    }
    Ok(leg)
}

fn build_cap_arguments(
    eval_date: Date,
    tenor: Period,
    strike: Rate,
    ibor: &Arc<IborIndex>,
) -> Result<CapArguments> {
    let leg = build_cap_floor_leg(eval_date, tenor, ibor)?;
    let mut args = CapArguments {
        start_dates: Vec::with_capacity(leg.len()),
        fixing_dates: Vec::with_capacity(leg.len()),
        end_dates: Vec::with_capacity(leg.len()),
        accrual_times: Vec::with_capacity(leg.len()),
        nominals: Vec::with_capacity(leg.len()),
        cap_rates: Vec::with_capacity(leg.len()),
        forwards: Vec::with_capacity(leg.len()),
        indexes: vec![None; leg.len()],
    };
    for cf in &leg {
        let fc = cf
            .as_floating_coupon()
            .ok_or_else(|| QlError::InvalidOperation("expected floating coupon".into()))?;
        args.start_dates.push(fc.accrual_start_date());
        args.fixing_dates.push(fc.fixing_date()?);
        args.end_dates.push(cf.date());
        args.accrual_times.push(fc.accrual_period());
        args.nominals.push(fc.nominal());
        args.cap_rates.push(strike);
        args.forwards.push(fc.rate(eval_date)?);
    }
    Ok(args)
}

fn black_cap_or_floor_price(
    eval_date: Date,
    tenor: Period,
    is_cap: bool,
    strike: Rate,
    ibor: &Arc<IborIndex>,
    yts: &Arc<dyn YieldTermStructure>,
    vol: &Arc<dyn OptionletVolatilityStructure>,
) -> Result<Real> {
    let leg = build_cap_floor_leg(eval_date, tenor, ibor)?;
    let pricer = BlackIborCouponPricer::new(Some(Arc::clone(vol)));
    let settlement = yts.reference_date();
    let mut total = 0.0;
    for cf in &leg {
        let pay_date = cf.date();
        if pay_date <= settlement {
            continue;
        }
        let fc = cf
            .as_floating_coupon()
            .ok_or_else(|| QlError::InvalidOperation("expected floating coupon".into()))?;
        let opt_rate = if is_cap {
            pricer.caplet_rate(fc, strike, eval_date)?
        } else {
            pricer.floorlet_rate(fc, strike, eval_date)?
        };
        total += opt_rate * fc.accrual_period() * fc.nominal() * yts.discount(pay_date, false)?;
    }
    Ok(total)
}

#[test]
fn test_markov_functional_send_sync() {
    assert_send_sync::<MarkovFunctional>();
    assert_send_sync::<Gaussian1dSwaptionPricer<MarkovFunctional>>();
    assert_send_sync::<Gaussian1dCapFloorPricer<MarkovFunctional>>();
}

#[test]
fn test_mf_state_process() -> Result<()> {
    let tol = 1e-10;
    let sp1 = MfStateProcess::new(0.0, Array::from_vec(vec![]), Array::from_vec(vec![1.0]))?;
    assert!((sp1.variance(0.0, 0.0, 1.0) - 1.0).abs() <= tol);
    assert!((sp1.variance(0.0, 0.0, 2.0) - 2.0).abs() <= tol);

    let times2 = Array::from_vec(vec![1.0, 2.0]);
    let vols2 = Array::from_vec(vec![1.0, 2.0, 3.0]);
    let sp2 = MfStateProcess::new(0.0, times2.clone(), vols2.clone())?;
    for &(t, expected) in &[
        (0.0, 1.0),
        (0.99, 1.0),
        (1.0, 2.0),
        (1.9, 2.0),
        (2.0, 3.0),
        (3.0, 3.0),
        (5.0, 3.0),
    ] {
        assert!((sp2.diffusion(t, 0.0) - expected).abs() <= tol);
    }
    for &(t0, dt, expected) in &[
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
        (0.0, 1.0, 1.0),
        (0.0, 1.5, 3.0),
        (0.0, 3.0, 14.0),
        (0.0, 5.0, 32.0),
        (1.2, 1.0, 5.0),
    ] {
        assert!((sp2.variance(t0, 0.0, dt) - expected).abs() <= tol);
    }

    let sp3 = MfStateProcess::new(0.01, times2, vols2)?;
    for &(t0, dt, expected) in &[
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.502_508_354_208),
        (0.0, 1.0, 1.010_067_001_34),
        (0.0, 1.5, 3.060_705_786_69),
        (0.0, 3.0, 14.593_551_393_3),
        (0.0, 5.0, 34.094_018_581_9),
        (1.2, 1.0, 5.181_302_573_58),
    ] {
        assert!((sp3.variance(t0, 0.0, dt) - expected).abs() <= tol);
    }
    Ok(())
}

fn check_digital_monotonicity(sec: &KahaleSmileSection, k_max: Real, tol: Real) -> Result<()> {
    let mut k = 0.0010;
    let mut prev = 1.0;
    while k <= k_max + tol {
        let dig = sec.digital_option_price(k, OptionType::Call, 1.0, 1e-5)?;
        assert!(
            dig <= prev + tol && dig >= 0.0,
            "arbitrage at k={k}: {prev} -> {dig}"
        );
        prev = dig;
        k += 0.0001;
    }
    Ok(())
}

fn build_interpolated_smile(
    t: Real,
    atm: Real,
    strikes: &[Rate],
    calls: &[Real],
) -> Result<Arc<dyn SmileSection>> {
    let std_devs = implied_std_devs(atm, strikes, calls)?;
    Ok(Arc::new(InterpolatedSmileSection::from_time(
        t,
        strikes.to_vec(),
        &std_devs,
        Some(atm),
        &Linear,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
        false,
    )?))
}

fn check_kahale_clean_smile(
    atm: Real,
    t: Real,
    strikes: &[Rate],
    money: &[Real],
    calls0: &[Real],
    tol: Real,
) -> Result<()> {
    let sec1 = build_interpolated_smile(t, atm, strikes, calls0)?;
    let ksec11 = KahaleSmileSection::new(
        Arc::clone(&sec1),
        Some(atm),
        false,
        false,
        false,
        money,
        1e-5,
        None,
        None,
    )?;
    assert!((ksec11.left_core_strike() - 0.01).abs() <= tol);
    assert!((ksec11.right_core_strike() - 0.10).abs() <= tol);
    let mut k = strikes[0];
    while k <= strikes[strikes.len() - 1] + tol {
        assert!(
            (sec1.option_price(k, OptionType::Call, 1.0)?
                - ksec11.option_price(k, OptionType::Call, 1.0)?)
            .abs()
                <= tol
        );
        k += 0.0001;
    }
    let ksec12 = KahaleSmileSection::new(
        Arc::clone(&sec1),
        Some(atm),
        true,
        false,
        false,
        money,
        1e-5,
        None,
        None,
    )?;
    assert!(
        (ksec12.left_core_strike() - 0.02).abs() <= tol
            || (ksec12.left_core_strike() - 0.01).abs() <= tol
    );
    assert!((ksec12.right_core_strike() - 0.10).abs() <= tol);
    for &s in &strikes[1..] {
        assert!(
            (sec1.option_price(s, OptionType::Call, 1.0)?
                - ksec12.option_price(s, OptionType::Call, 1.0)?)
            .abs()
                <= tol
        );
    }
    check_digital_monotonicity(&ksec11, 2.0 * strikes[9], tol)?;
    check_digital_monotonicity(&ksec12, 2.0 * strikes[9], tol)?;

    let ksec13 =
        KahaleSmileSection::new(sec1, Some(atm), false, true, false, money, 1e-5, None, None)?;
    k = strikes[9];
    let mut prev13 = ksec13.digital_option_price(k - 0.0010, OptionType::Call, 1.0, 1e-5)?;
    while k <= 10.0 * strikes[9] + tol {
        let dig = ksec13.digital_option_price(k, OptionType::Call, 1.0, 1e-5)?;
        assert!(dig <= prev13 + tol && dig >= 0.0);
        prev13 = dig;
        k += 0.0001;
    }
    Ok(())
}

#[test]
fn test_kahale_smile_section() -> Result<()> {
    let tol = 1e-8;
    let atm = 0.05;
    let t: Real = 1.0;
    let strikes = vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10];
    let money: Vec<Real> = strikes.iter().map(|&s| s / atm).collect();
    let calls0: Vec<Real> = strikes
        .iter()
        .map(|&s| black_formula(OptionType::Call, s, atm, 0.50 * t.sqrt(), 1.0, 0.0))
        .collect::<Result<Vec<_>>>()?;
    check_kahale_clean_smile(atm, t, &strikes, &money, &calls0, tol)?;

    let mut calls1 = calls0.clone();
    calls1[0] = (atm - strikes[0]) + 0.0010;
    let sec2 = build_interpolated_smile(t, atm, &strikes, &calls1)?;
    let ksec21 = KahaleSmileSection::new(
        Arc::clone(&sec2),
        Some(atm),
        false,
        false,
        false,
        &money,
        1e-5,
        None,
        None,
    )?;
    let ksec22 =
        KahaleSmileSection::new(sec2, Some(atm), true, false, true, &money, 1e-5, None, None)?;
    assert!((ksec21.left_core_strike() - 0.02).abs() <= tol);
    assert!((ksec22.left_core_strike() - 0.02).abs() <= tol);
    assert!((ksec21.right_core_strike() - 0.10).abs() <= tol);
    assert!((ksec22.right_core_strike() - 0.10).abs() <= tol);
    check_digital_monotonicity(&ksec21, 2.0 * strikes[9], tol)?;
    check_digital_monotonicity(&ksec22, 2.0 * strikes[9], tol)?;

    let mut calls2 = calls0;
    calls2[8] = 0.9 * calls2[9] + 0.1 * calls2[8];
    let sec3 = build_interpolated_smile(t, atm, &strikes, &calls2)?;
    let ksec31 = KahaleSmileSection::new(
        Arc::clone(&sec3),
        Some(atm),
        false,
        false,
        false,
        &money,
        1e-5,
        None,
        None,
    )?;
    let ksec32 =
        KahaleSmileSection::new(sec3, Some(atm), true, false, true, &money, 1e-5, None, None)?;
    assert!((ksec31.left_core_strike() - 0.01).abs() <= tol);
    assert!(
        (ksec32.left_core_strike() - 0.02).abs() <= tol
            || (ksec32.left_core_strike() - 0.01).abs() <= tol
    );
    assert!((ksec31.right_core_strike() - 0.08).abs() <= tol);
    assert!((ksec32.right_core_strike() - 0.10).abs() <= tol);
    check_digital_monotonicity(&ksec31, 2.0 * strikes[9], tol)?;
    check_digital_monotonicity(&ksec32, 2.0 * strikes[9], tol)?;
    Ok(())
}

#[test]
fn test_smile_section_utils_w_shaped_smile() -> Result<()> {
    let atm = 0.05;
    let t: Real = 1.0;
    let strikes = vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10];
    let vols = [0.35, 0.15, 0.40, 0.15, 0.35, 0.15, 0.40, 0.15, 0.35, 0.20];
    let money: Vec<Real> = strikes.iter().map(|&s| s / atm).collect();
    let calls: Vec<Real> = strikes
        .iter()
        .zip(vols.iter())
        .map(|(&s, &v)| black_formula(OptionType::Call, s, atm, v * t.sqrt(), 1.0, 0.0))
        .collect::<Result<Vec<_>>>()?;
    let std_devs = implied_std_devs(atm, &strikes, &calls)?;
    let sec = InterpolatedSmileSection::from_time(
        t,
        strikes,
        &std_devs,
        Some(atm),
        &Linear,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
        false,
    )?;
    let utils = SmileSectionUtils::new(&sec, &money, Some(atm), false)?;
    let (left, right) = utils.arbitrage_free_indices();
    assert!(right > left, "left={left} right={right}");
    Ok(())
}

fn check_model_outputs(label: &str, mf: &MarkovFunctional, tol0: Real, tol1: Real) -> Result<()> {
    let out = mf.model_outputs()?;
    for (i, (&mkt, &mdl)) in out
        .market_zero_rate
        .iter()
        .zip(out.model_zero_rate.iter())
        .enumerate()
    {
        assert!(
            (mkt - mdl).abs() <= tol0,
            "{label} zero rate[{i}]: mkt={mkt} mdl={mdl}"
        );
    }
    for i in 0..out.expiries.len() {
        for j in 0..out.smile_strikes[i].len() {
            let dc = (out.market_call_premium[i][j] - out.model_call_premium[i][j]).abs();
            let dp = (out.market_put_premium[i][j] - out.model_put_premium[i][j]).abs();
            assert!(dc <= tol1, "{label} call[{i}][{j}]: diff={dc}");
            assert!(dp <= tol1, "{label} put[{i}][{j}]: diff={dp}");
        }
    }
    Ok(())
}

#[test]
fn test_calibration_one_instrument_set() -> Result<()> {
    let eval_date = eval_date_2012()?;
    let tol = 0.0001;
    let flat_yts = flat_yts(eval_date)?;
    let (md0_yts, md0_swaption, _, md0_caplet) = cached_md0_market(eval_date)?;
    let flat_swaption = flat_swaption_vts(eval_date)?;
    let flat_caplet = flat_optionlet_vts(eval_date)?;
    let swap_base = EuriborSwapIsdaFixA::new(Period::new(1, TimeUnit::Years))?.into_swap_index();
    let ibor_base = Euribor6M::new().into_ibor();
    let money = vec![0.1, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0, 5.0];

    let s1 = MarkovFunctionalSettings {
        y_grid_points: 64,
        gauss_hermite_points: 32,
        adjustments: MarkovFunctionalAdjustments::KAHALE_SMILE
            | MarkovFunctionalAdjustments::SMILE_EXPONENTIAL_EXTRAPOLATION,
        smile_moneyness_checkpoints: money.clone(),
        ..Default::default()
    };
    let mf1 = MarkovFunctional::from_swaption_vol(
        Arc::clone(&flat_yts),
        0.01,
        vec![],
        vec![1.0],
        flat_swaption,
        &expiries_cal_basket_1(eval_date)?,
        &tenors_cal_basket_1(),
        swap_base.clone(),
        s1,
    )?;
    check_model_outputs("Basket1/flat", &mf1, tol, tol)?;

    let s2 = MarkovFunctionalSettings {
        y_grid_points: 64,
        gauss_hermite_points: 32,
        adjustments: MarkovFunctionalAdjustments::ADJUST_NONE,
        smile_moneyness_checkpoints: money.clone(),
        ..Default::default()
    };
    let mf2 = MarkovFunctional::from_caplet_vol(
        flat_yts,
        0.01,
        vec![],
        vec![1.0],
        flat_caplet,
        &expiries_cal_basket_2(eval_date)?,
        ibor_base.clone(),
        s2,
    )?;
    check_model_outputs("Basket2/flat", &mf2, tol, tol)?;

    let s3 = MarkovFunctionalSettings {
        y_grid_points: 128,
        gauss_hermite_points: 64,
        smile_moneyness_checkpoints: money.clone(),
        ..Default::default()
    };
    let mf3 = MarkovFunctional::from_swaption_vol(
        Arc::clone(&md0_yts),
        0.01,
        vec![],
        vec![1.0],
        md0_swaption,
        &expiries_cal_basket_1(eval_date)?,
        &tenors_cal_basket_1(),
        swap_base,
        s3,
    )?;
    check_model_outputs("Basket1/md0", &mf3, tol, tol)?;

    let s4 = MarkovFunctionalSettings {
        y_grid_points: 64,
        gauss_hermite_points: 32,
        smile_moneyness_checkpoints: money,
        ..Default::default()
    };
    let mf4 = MarkovFunctional::from_caplet_vol(
        md0_yts,
        0.01,
        vec![],
        vec![1.0],
        md0_caplet,
        &expiries_cal_basket_2(eval_date)?,
        ibor_base,
        s4,
    )?;
    check_model_outputs("Basket2/md0", &mf4, tol, tol)?;
    Ok(())
}

fn check_swaption_vanilla_engine(
    label: &str,
    eval_date: Date,
    yts: &Arc<dyn YieldTermStructure>,
    vol_vts: &Arc<dyn SwaptionVolatilityStructure>,
    mf: Arc<RwLock<MarkovFunctional>>,
    apply_smile_correction: bool,
    tol: Real,
) -> Result<()> {
    let out = {
        let g = mf
            .read()
            .map_err(|_| QlError::InvalidOperation("poisoned".into()))?;
        g.model_outputs()?
    };
    let pricer = Gaussian1dSwaptionPricer::with_params(mf, 64, 7.0, true, false, None);
    let ibor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(yts))).into_ibor());
    let cal = Calendar::new(Target::new());

    for i in 0..out.expiries.len() {
        let eff = cal.advance(
            out.expiries[i],
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        for j in 0..out.smile_strikes[0].len() {
            let k = out.smile_strikes[i][j];
            let (fix_c, flt_c) = build_vanilla_swap_legs(out.tenors[i], k, eff, &ibor)?;
            let mf_c = pricer.price_swaption_from_legs(
                SwapType::Payer,
                &fix_c,
                &flt_c,
                Some(&ibor),
                None,
                &[out.expiries[i]],
            )?;
            let mf_p = pricer.price_swaption_from_legs(
                SwapType::Receiver,
                &fix_c,
                &flt_c,
                Some(&ibor),
                None,
                &[out.expiries[i]],
            )?;
            let (bk_c, _) = black_swaption_price_and_vega(
                OptionType::Call,
                k,
                out.expiries[i],
                out.tenors[i],
                eff,
                &ibor,
                yts,
                vol_vts,
            )?;
            let (bk_p, _) = black_swaption_price_and_vega(
                OptionType::Put,
                k,
                out.expiries[i],
                out.tenors[i],
                eff,
                &ibor,
                yts,
                vol_vts,
            )?;
            let corr_c = if apply_smile_correction {
                out.market_call_premium[i][j] - out.market_raw_call_premium[i][j]
            } else {
                0.0
            };
            let corr_p = if apply_smile_correction {
                out.market_put_premium[i][j] - out.market_raw_put_premium[i][j]
            } else {
                0.0
            };
            assert!(
                (bk_c - mf_c + corr_c).abs() <= tol,
                "{label} call[{i}][{j}] bk={bk_c} mf={mf_c}"
            );
            assert!(
                (bk_p - mf_p + corr_p).abs() <= tol,
                "{label} put[{i}][{j}] bk={bk_p} mf={mf_p}"
            );
        }
    }
    let _ = eval_date;
    Ok(())
}

fn check_capfloor_vanilla_engine(
    label: &str,
    eval_date: Date,
    yts: &Arc<dyn YieldTermStructure>,
    vol_vts: &Arc<dyn OptionletVolatilityStructure>,
    mf: Arc<RwLock<MarkovFunctional>>,
    strikes: &[Rate],
    tol: Real,
) -> Result<()> {
    let ibor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(yts))).into_ibor());
    let pricer = Gaussian1dCapFloorPricer::with_params(mf, 64, 7.0, true, false, None);
    let tenor = Period::new(5, TimeUnit::Years);
    for &k in strikes {
        let args = build_cap_arguments(eval_date, tenor, k, &ibor)?;
        let bk_cap = black_cap_or_floor_price(eval_date, tenor, true, k, &ibor, yts, vol_vts)?;
        let mf_cap = pricer.price(OptionType::Call, &args)?;
        assert!(
            (bk_cap - mf_cap).abs() <= tol,
            "{label} cap({k}) bk={bk_cap} mf={mf_cap}"
        );

        let bk_flr = black_cap_or_floor_price(eval_date, tenor, false, k, &ibor, yts, vol_vts)?;
        let mf_flr = pricer.price(OptionType::Put, &args)?;
        assert!(
            (bk_flr - mf_flr).abs() <= tol,
            "{label} floor({k}) bk={bk_flr} mf={mf_flr}"
        );
    }
    Ok(())
}

#[test]
fn test_vanilla_engines() -> Result<()> {
    let eval_date = eval_date_2012()?;
    let tol = 0.0001;
    let flat_yts = flat_yts(eval_date)?;
    let (md0_yts, md0_swaption, _, md0_caplet) = cached_md0_market(eval_date)?;
    let flat_swaption = flat_swaption_vts(eval_date)?;
    let flat_caplet = flat_optionlet_vts(eval_date)?;
    let swap_base = EuriborSwapIsdaFixA::new(Period::new(1, TimeUnit::Years))?.into_swap_index();
    let money = vec![0.1, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0, 5.0];

    let s = MarkovFunctionalSettings {
        y_grid_points: 64,
        gauss_hermite_points: 32,
        smile_moneyness_checkpoints: money,
        ..Default::default()
    };

    let mf1 = Arc::new(RwLock::new(MarkovFunctional::from_swaption_vol(
        Arc::clone(&flat_yts),
        0.01,
        vec![],
        vec![1.0],
        Arc::clone(&flat_swaption),
        &expiries_cal_basket_1(eval_date)?,
        &tenors_cal_basket_1(),
        swap_base.clone(),
        s.clone(),
    )?));
    check_swaption_vanilla_engine(
        "Basket1/flat",
        eval_date,
        &flat_yts,
        &flat_swaption,
        mf1,
        false,
        tol,
    )?;

    let ibor2 = Euribor6M::with_forwarding(Some(Arc::clone(&flat_yts))).into_ibor();
    let mut s2 = s.clone();
    s2.gauss_hermite_points = 16;
    let mf2 = Arc::new(RwLock::new(MarkovFunctional::from_caplet_vol(
        Arc::clone(&flat_yts),
        0.01,
        vec![],
        vec![1.0],
        Arc::clone(&flat_caplet),
        &expiries_cal_basket_2(eval_date)?,
        ibor2,
        s2,
    )?));
    check_capfloor_vanilla_engine(
        "Basket2/flat",
        eval_date,
        &flat_yts,
        &flat_caplet,
        mf2,
        &[0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10],
        tol,
    )?;

    let mf3 = Arc::new(RwLock::new(MarkovFunctional::from_swaption_vol(
        Arc::clone(&md0_yts),
        0.01,
        vec![],
        vec![1.0],
        Arc::clone(&md0_swaption),
        &expiries_cal_basket_1(eval_date)?,
        &tenors_cal_basket_1(),
        swap_base,
        s.clone(),
    )?));
    check_swaption_vanilla_engine(
        "Basket1/md0",
        eval_date,
        &md0_yts,
        &md0_swaption,
        mf3,
        true,
        tol,
    )?;

    let ibor4 = Euribor6M::with_forwarding(Some(Arc::clone(&md0_yts))).into_ibor();
    let mf4 = Arc::new(RwLock::new(MarkovFunctional::from_caplet_vol(
        Arc::clone(&md0_yts),
        0.01,
        vec![],
        vec![1.0],
        Arc::clone(&md0_caplet),
        &expiries_cal_basket_2(eval_date)?,
        ibor4,
        s,
    )?));
    check_capfloor_vanilla_engine(
        "Basket2/md0",
        eval_date,
        &md0_yts,
        &md0_caplet,
        mf4,
        &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        tol,
    )?;
    Ok(())
}

fn make_coterminal_swaption_helpers(
    eval_date: Date,
    yts: &Arc<dyn YieldTermStructure>,
    ibor: &Arc<IborIndex>,
    helper_vols: &[Real; 4],
    pricer: &Arc<dyn SwaptionPricer>,
) -> Result<Vec<SwaptionHelper>> {
    let dc30 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let dc360 = DayCounter::new(Actual360::new());
    (1..=4)
        .map(|y| {
            let mut h = SwaptionHelper::new(
                Period::new(y, TimeUnit::Years),
                Period::new(5 - y, TimeUnit::Years),
                Arc::new(SimpleQuote::new(helper_vols[(y - 1) as usize])),
                Arc::clone(ibor),
                Period::new(1, TimeUnit::Years),
                dc30.clone(),
                dc360.clone(),
                Arc::clone(yts),
                CalibrationErrorType::RelativePriceError,
                None,
                1.0,
                VolatilityType::ShiftedLognormal,
                0.0,
                eval_date,
            )?;
            h.set_pricer(Arc::clone(pricer));
            Ok(h)
        })
        .collect()
}

fn run_two_set_calibration_case(
    eval_date: Date,
    yts: &Arc<dyn YieldTermStructure>,
    vol_vts: &Arc<dyn SwaptionVolatilityStructure>,
    helper_vols: &[Real; 4],
    vol_step_dates: &[Date],
) -> Result<()> {
    let swap_base = EuriborSwapIsdaFixA::new(Period::new(1, TimeUnit::Years))?.into_swap_index();
    let ibor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(yts))).into_ibor());
    let s = MarkovFunctionalSettings {
        y_grid_points: 64,
        gauss_hermite_points: 32,
        smile_moneyness_checkpoints: vec![0.1, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0, 5.0],
        ..Default::default()
    };
    let mut mf = Arc::new(RwLock::new(MarkovFunctional::from_swaption_vol(
        Arc::clone(yts),
        0.01,
        vol_step_dates.to_vec(),
        vec![1.0; 5],
        Arc::clone(vol_vts),
        &expiries_cal_basket_1(eval_date)?,
        &tenors_cal_basket_1(),
        swap_base,
        s,
    )?));
    let pricer: Arc<dyn SwaptionPricer> = Arc::new(Gaussian1dSwaptionPricer::with_params(
        Arc::clone(&mf),
        64,
        7.0,
        true,
        false,
        None,
    ));
    let mut helpers =
        make_coterminal_swaption_helpers(eval_date, yts, &ibor, helper_vols, &pricer)?;
    let fix_params = mf
        .read()
        .map_err(|_| QlError::InvalidOperation("poisoned".into()))?
        .fixed_first_volatility();
    let mut om = LevenbergMarquardt::default();
    let ec = EndCriteria::new(1000, Some(500), 1e-2, 1e-2, Some(1e-2))?;
    calibrate_model(&mut mf, &mut helpers, &mut om, &ec, None, &[], &fix_params)?;

    let cal = Calendar::new(Target::new());
    for y in 1..=4 {
        let exp = cal.advance(
            eval_date,
            y,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?;
        let eff = cal.advance(
            exp,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let tenor = Period::new(5 - y, TimeUnit::Years);
        let atm = EuriborSwapIsdaFixA::with_forwarding(tenor, Some(Arc::clone(yts)))?
            .forecast_fixing(exp)?;
        let const_v = Arc::new(ConstantSwaptionVolatility::from_settlement_days(
            eval_date,
            0,
            Calendar::new(Target::new()),
            BusinessDayConvention::ModifiedFollowing,
            helper_vols[(y - 1) as usize],
            DayCounter::new(Actual365Fixed::new()),
            VolatilityType::ShiftedLognormal,
            0.0,
        )?) as Arc<dyn SwaptionVolatilityStructure>;
        let (bk_p, vega) = black_swaption_price_and_vega(
            OptionType::Call,
            atm,
            exp,
            tenor,
            eff,
            &ibor,
            yts,
            &const_v,
        )?;
        let (fix_leg, flt_leg) = build_vanilla_swap_legs(tenor, atm, eff, &ibor)?;
        let mf_pricer =
            Gaussian1dSwaptionPricer::with_params(Arc::clone(&mf), 64, 7.0, true, false, None);
        let mf_p = mf_pricer.price_swaption_from_legs(
            SwapType::Payer,
            &fix_leg,
            &flt_leg,
            Some(&ibor),
            None,
            &[exp],
        )?;
        assert!(
            (bk_p - mf_p).abs() / vega <= 0.1,
            "y={y}: bk={bk_p} mf={mf_p} vega={vega}"
        );
    }
    Ok(())
}

#[test]
fn test_calibration_two_instrument_sets() -> Result<()> {
    let eval_date = eval_date_2012()?;
    let cal = Calendar::new(Target::new());
    let vol_step_dates: Vec<Date> = (1..=4)
        .map(|y| {
            cal.advance(
                eval_date,
                y,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let yts_flat = flat_yts(eval_date)?;
    let vts_flat = flat_swaption_vts(eval_date)?;
    run_two_set_calibration_case(eval_date, &yts_flat, &vts_flat, &[0.20; 4], &vol_step_dates)?;

    let (yts_md0, vts_md0, cube_md0, _) = cached_md0_market(eval_date)?;
    let mut vols2 = [0.0; 4];
    for y in 1..=4 {
        let opt_p = Period::new(y, TimeUnit::Years);
        let swp_p = Period::new(5 - y, TimeUnit::Years);
        let k = cube_md0.atm_strike_tenor(opt_p, swp_p)?;
        vols2[(y - 1) as usize] = vts_md0.volatility_tenor(opt_p, swp_p, k, false)?;
    }
    run_two_set_calibration_case(eval_date, &yts_md0, &vts_md0, &vols2, &vol_step_dates)?;
    Ok(())
}

#[test]
fn test_bermudan_swaption() -> Result<()> {
    let eval_date = eval_date_2012()?;
    let tol = 0.0001;
    let (yts, swaption_vts, _, _) = cached_md0_market(eval_date)?;
    let swap_base = EuriborSwapIsdaFixA::new(Period::new(1, TimeUnit::Years))?.into_swap_index();
    let ibor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&yts))).into_ibor());

    let s = MarkovFunctionalSettings {
        y_grid_points: 32,
        gauss_hermite_points: 16,
        ..Default::default()
    };
    let mf = Arc::new(RwLock::new(MarkovFunctional::from_swaption_vol(
        Arc::clone(&yts),
        0.01,
        vec![],
        vec![1.0],
        swaption_vts,
        &expiries_cal_basket_3(eval_date)?,
        &tenors_cal_basket_3(),
        swap_base,
        s,
    )?));
    let pricer = Gaussian1dSwaptionPricer::with_params(mf, 64, 7.0, true, false, None);
    let eff = Calendar::new(Target::new()).advance(
        eval_date,
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let (fixed_leg, float_leg) =
        build_vanilla_swap_legs(Period::new(10, TimeUnit::Years), 0.03, eff, &ibor)?;
    let expiries = expiries_cal_basket_3(eval_date)?;

    let cached_values = [
        0.0030757, 0.0107344, 0.0179862, 0.0225881, 0.0243215, 0.0229148, 0.0191415, 0.0139035,
        0.0076354,
    ];
    for (&exp, &cached) in expiries.iter().zip(cached_values.iter()) {
        let npv = pricer.price_swaption_from_legs(
            SwapType::Payer,
            &fixed_leg,
            &float_leg,
            Some(&ibor),
            None,
            &[exp],
        )?;
        assert!(
            (npv - cached).abs() <= tol,
            "European npv={npv} cached={cached}"
        );
    }
    let bermudan_npv = pricer.price_swaption_from_legs(
        SwapType::Payer,
        &fixed_leg,
        &float_leg,
        Some(&ibor),
        None,
        &expiries,
    )?;
    let cached_bermudan = 0.0327776;
    assert!(
        (bermudan_npv - cached_bermudan).abs() <= tol,
        "Bermudan npv={bermudan_npv} cached={cached_bermudan}"
    );
    Ok(())
}
