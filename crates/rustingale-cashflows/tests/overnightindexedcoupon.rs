//! Integration tests ported 100% from QuantLib C++
//! `test-suite/overnightindexedcoupon.cpp` (all 45 `BOOST_AUTO_TEST_CASE` tests).

use std::sync::Arc;

use rustingale_cashflows::{
    ArithmeticAveragedOvernightIndexedCouponPricer, BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer, CappedFlooredOvernightIndexedCoupon, CashFlow,
    CashFlows, CompoundingOvernightIndexedCouponPricer, Coupon, FloatingRateCoupon,
    FloatingRateCouponPricer, Leg, OvernightIndexedCoupon, OvernightIndexedCouponPricer,
    OvernightLeg,
};
use rustingale_core::{Compounding, Natural, Rate, Real, Rounding, Spread};
use rustingale_indexes::{
    Estr, FixingHistory, Index, InterestRateIndex, OvernightIndex, RateAveragingType, Sofr,
};
use rustingale_math::interpolations::{Cubic, Extrapolator};
use rustingale_termstructures::{
    ConstantOptionletVolatility, DiscountCurve, FlatForward, InterpolatedZeroCurve,
    OptionletVolatilityStructure, VolatilityType, YieldTermStructure,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::calendars::weekends_only::WeekendsOnly;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit,
};

fn d(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn flat_rate(reference_date: Date, forward: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference_date, forward, dc).unwrap())
}

fn check_ois_coupon_result(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let err = (calculated - expected).abs();
    assert!(
        err <= tolerance,
        "Failed to reproduce {what}:\n    expected:   {expected:.12}\n    calculated: {calculated:.12}\n    error:      {err:.12}"
    );
}

fn check_close_pct(what: &str, actual: Real, expected: Real, pct_tolerance: Real) {
    let tol = pct_tolerance * 0.01;
    let diff = (actual - expected).abs();
    let ok = if expected == 0.0 && actual == 0.0 {
        true
    } else {
        diff <= tol * actual.abs() && diff <= tol * expected.abs()
    };
    assert!(
        ok,
        "Failed {what} closeness check:\n    expected: {expected:.12}\n    actual:   {actual:.12}\n    diff:     {diff:.12}"
    );
}

struct CommonVars {
    today: Date,
    notional: Real,
    sofr: Arc<OvernightIndex>,
    forecast_curve: Option<Arc<dyn YieldTermStructure>>,
}

impl CommonVars {
    fn with_eval_date(evaluation_date: Date) -> Self {
        let history = FixingHistory::new();
        let sofr_base = Sofr::new().with_fixing_history(history);

        let past_dates = vec![
            d(21, Month::June, 2019),
            d(24, Month::June, 2019),
            d(25, Month::June, 2019),
            d(26, Month::June, 2019),
            d(27, Month::June, 2019),
            d(28, Month::June, 2019),
            d(1, Month::July, 2019),
            d(2, Month::July, 2019),
            d(3, Month::July, 2019),
            d(5, Month::July, 2019),
            d(8, Month::July, 2019),
            d(9, Month::July, 2019),
            d(10, Month::July, 2019),
            d(11, Month::July, 2019),
            d(12, Month::July, 2019),
            d(15, Month::July, 2019),
            d(16, Month::July, 2019),
            d(17, Month::July, 2019),
            d(18, Month::July, 2019),
            d(19, Month::July, 2019),
            d(22, Month::July, 2019),
            d(23, Month::July, 2019),
            d(24, Month::July, 2019),
            d(25, Month::July, 2019),
            d(26, Month::July, 2019),
            d(29, Month::July, 2019),
            d(30, Month::July, 2019),
            d(31, Month::July, 2019),
            d(1, Month::August, 2019),
            d(2, Month::August, 2019),
            d(5, Month::August, 2019),
            d(18, Month::October, 2021),
            d(19, Month::October, 2021),
            d(20, Month::October, 2021),
            d(21, Month::October, 2021),
            d(22, Month::October, 2021),
            d(25, Month::October, 2021),
            d(26, Month::October, 2021),
            d(27, Month::October, 2021),
            d(28, Month::October, 2021),
            d(29, Month::October, 2021),
            d(1, Month::November, 2021),
            d(2, Month::November, 2021),
            d(3, Month::November, 2021),
            d(4, Month::November, 2021),
            d(5, Month::November, 2021),
            d(8, Month::November, 2021),
            d(9, Month::November, 2021),
            d(10, Month::November, 2021),
            d(12, Month::November, 2021),
            d(15, Month::November, 2021),
            d(16, Month::November, 2021),
            d(17, Month::November, 2021),
            d(18, Month::November, 2021),
            d(19, Month::November, 2021),
            d(22, Month::November, 2021),
        ];
        let past_rates = vec![
            0.0237, 0.0239, 0.0241, 0.0243, 0.0242, 0.025, 0.0242, 0.0251, 0.0256, 0.0259, 0.0248,
            0.0245, 0.0246, 0.0241, 0.0236, 0.0246, 0.0247, 0.0247, 0.0246, 0.0241, 0.024, 0.024,
            0.0241, 0.0242, 0.0241, 0.024, 0.0239, 0.0255, 0.0219, 0.0219, 0.0213, 0.0008, 0.0009,
            0.0008, 0.0010, 0.0012, 0.0011, 0.0013, 0.0012, 0.0012, 0.0008, 0.0009, 0.0010, 0.0011,
            0.0014, 0.0013, 0.0011, 0.0009, 0.0008, 0.0007, 0.0008, 0.0008, 0.0007, 0.0009, 0.0010,
            0.0009,
        ];

        sofr_base
            .add_fixings(&past_dates, &past_rates, false)
            .unwrap();

        Self {
            today: evaluation_date,
            notional: 10000.0,
            sofr: Arc::new(sofr_base.into_overnight()),
            forecast_curve: None,
        }
    }

    fn new() -> Self {
        Self::with_eval_date(d(23, Month::November, 2021))
    }

    fn link_forecast_curve(&mut self, curve: Arc<dyn YieldTermStructure>) {
        let updated = self.sofr.clone_with_forwarding(Some(Arc::clone(&curve)));
        self.forecast_curve = Some(curve);
        self.sofr = Arc::new(updated);
    }

    #[allow(clippy::too_many_arguments)]
    fn try_make_coupon(
        &self,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        lockout_days: Natural,
        apply_observation_shift: bool,
        telescopic_value_dates: bool,
        averaging: RateAveragingType,
        payment_date: Option<Date>,
        notional: Real,
        day_counter: Option<DayCounter>,
        rate_computation_start_date: Option<Date>,
        rate_computation_end_date: Option<Date>,
        ex_coupon_date: Option<Date>,
    ) -> rustingale_core::Result<Arc<OvernightIndexedCoupon>> {
        OvernightIndexedCoupon::new(
            payment_date.unwrap_or(end_date),
            notional,
            start_date,
            end_date,
            Arc::clone(&self.sofr),
            1.0,
            0.0,
            None,
            None,
            day_counter,
            telescopic_value_dates,
            if telescopic_value_dates {
                Some(self.today)
            } else {
                None
            },
            averaging,
            fixing_days,
            lockout_days,
            apply_observation_shift,
            false,
            rate_computation_start_date,
            rate_computation_end_date,
            ex_coupon_date,
            None,
        )
        .map(Arc::new)
    }

    fn make_coupon(&self, start_date: Date, end_date: Date) -> Arc<OvernightIndexedCoupon> {
        self.try_make_coupon(
            start_date,
            end_date,
            None,
            0,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    fn make_spreaded_coupon(
        &self,
        start_date: Date,
        end_date: Date,
        spread: Spread,
        compound_spread_daily: bool,
    ) -> Arc<OvernightIndexedCoupon> {
        Arc::new(
            OvernightIndexedCoupon::new(
                end_date,
                self.notional,
                start_date,
                end_date,
                Arc::clone(&self.sofr),
                1.0,
                spread,
                None,
                None,
                None,
                false,
                None,
                RateAveragingType::Compound,
                None,
                0,
                false,
                compound_spread_daily,
                None,
                None,
                None,
                None,
            )
            .unwrap(),
        )
    }
}

struct BlackONPricerVars {
    today: Date,
    notional: Real,
    vol: Arc<dyn OptionletVolatilityStructure>,
    sofr: Arc<OvernightIndex>,
    dc: DayCounter,
}

impl BlackONPricerVars {
    fn new() -> Self {
        let today = d(1, Month::July, 2025);
        let dc = DayCounter::new(Actual360::new());
        let forecast_curve = flat_rate(today, 0.04, dc.clone());
        let sofr = Arc::new(Sofr::with_forwarding(Some(forecast_curve)).into_overnight());
        let vol: Arc<dyn OptionletVolatilityStructure> =
            Arc::new(ConstantOptionletVolatility::new(
                today,
                Calendar::new(Target::new()),
                BusinessDayConvention::Following,
                0.1,
                dc.clone(),
                VolatilityType::ShiftedLognormal,
                0.0,
            ));
        Self {
            today,
            notional: 1_000_000.0,
            vol,
            sofr,
            dc,
        }
    }

    fn make_base_coupon(
        &self,
        start: Date,
        end: Date,
        avg_method: RateAveragingType,
    ) -> Arc<OvernightIndexedCoupon> {
        let on_coupon = Arc::new(
            OvernightIndexedCoupon::new(
                end,
                self.notional,
                start,
                end,
                Arc::clone(&self.sofr),
                1.0,
                0.0,
                None,
                None,
                Some(self.dc.clone()),
                false,
                None,
                avg_method,
                None,
                0,
                false,
                false,
                None,
                None,
                None,
                None,
            )
            .unwrap(),
        );

        match avg_method {
            RateAveragingType::Compound => {
                on_coupon
                    .set_pricer(Some(Arc::new(
                        CompoundingOvernightIndexedCouponPricer::new(None, false),
                    )))
                    .unwrap();
            }
            RateAveragingType::Simple => {
                on_coupon
                    .set_pricer(Some(Arc::new(
                        ArithmeticAveragedOvernightIndexedCouponPricer::new(false),
                    )))
                    .unwrap();
            }
            _ => unreachable!("unhandled RateAveragingType"),
        }
        on_coupon
    }

    fn make_coupon(
        &self,
        start: Date,
        end: Date,
        cap: Option<Rate>,
        floor: Option<Rate>,
        avg_method: RateAveragingType,
    ) -> Arc<CappedFlooredOvernightIndexedCoupon> {
        let on_coupon = self.make_base_coupon(start, end, avg_method);
        Arc::new(
            CappedFlooredOvernightIndexedCoupon::new(on_coupon, cap, floor, false, false).unwrap(),
        )
    }
}

struct CommonVarsONLeg {
    today: Date,
    notional: Real,
    sofr: Arc<OvernightIndex>,
    forecast_curve: Option<Arc<dyn YieldTermStructure>>,
    leg_schedule: Schedule,
    dc: DayCounter,
}

impl CommonVarsONLeg {
    fn new() -> Self {
        let today = d(1, Month::June, 2025);
        let dc = DayCounter::new(Actual360::new());
        let history = FixingHistory::new();
        let sofr_base = Sofr::new().with_fixing_history(history);

        let leg_schedule = Schedule::new(
            d(1, Month::July, 2025),
            d(1, Month::July, 2026),
            Period::new(3, TimeUnit::Months),
            Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond)),
            BusinessDayConvention::ModifiedFollowing,
            BusinessDayConvention::ModifiedFollowing,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap();

        let past_dates = vec![
            d(2, Month::June, 2025),
            d(3, Month::June, 2025),
            d(4, Month::June, 2025),
            d(5, Month::June, 2025),
            d(6, Month::June, 2025),
            d(9, Month::June, 2025),
            d(10, Month::June, 2025),
            d(11, Month::June, 2025),
            d(12, Month::June, 2025),
            d(13, Month::June, 2025),
            d(16, Month::June, 2025),
            d(17, Month::June, 2025),
            d(18, Month::June, 2025),
            d(20, Month::June, 2025),
            d(23, Month::June, 2025),
            d(24, Month::June, 2025),
            d(25, Month::June, 2025),
            d(26, Month::June, 2025),
            d(27, Month::June, 2025),
            d(30, Month::June, 2025),
            d(1, Month::July, 2025),
            d(2, Month::July, 2025),
            d(3, Month::July, 2025),
            d(7, Month::July, 2025),
            d(8, Month::July, 2025),
            d(9, Month::July, 2025),
            d(10, Month::July, 2025),
            d(11, Month::July, 2025),
            d(14, Month::July, 2025),
            d(15, Month::July, 2025),
            d(16, Month::July, 2025),
            d(17, Month::July, 2025),
            d(18, Month::July, 2025),
            d(21, Month::July, 2025),
            d(22, Month::July, 2025),
            d(23, Month::July, 2025),
            d(24, Month::July, 2025),
            d(25, Month::July, 2025),
            d(28, Month::July, 2025),
            d(29, Month::July, 2025),
            d(30, Month::July, 2025),
            d(31, Month::July, 2025),
            d(1, Month::August, 2025),
        ];
        let past_rates = vec![
            0.0435, 0.0432, 0.0428, 0.0429, 0.0429, 0.0429, 0.0428, 0.0428, 0.0428, 0.0428, 0.0432,
            0.0431, 0.0428, 0.0429, 0.0429, 0.0430, 0.0436, 0.0440, 0.0439, 0.0445, 0.0444, 0.0440,
            0.0435, 0.0433, 0.0434, 0.0432, 0.0431, 0.0431, 0.0433, 0.0437, 0.0434, 0.0434, 0.0430,
            0.0428, 0.0428, 0.0428, 0.0430, 0.0436, 0.0436, 0.0436, 0.0432, 0.0439, 0.0434,
        ];
        sofr_base
            .add_fixings(&past_dates, &past_rates, false)
            .unwrap();

        Self {
            today,
            notional: 1_000_000.0,
            sofr: Arc::new(sofr_base.into_overnight()),
            forecast_curve: None,
            leg_schedule,
            dc,
        }
    }

    fn link_forecast_curve(&mut self, curve: Arc<dyn YieldTermStructure>) {
        let updated = self.sofr.clone_with_forwarding(Some(Arc::clone(&curve)));
        self.forecast_curve = Some(curve);
        self.sofr = Arc::new(updated);
    }

    fn setup_forecast_curve(&mut self) {
        let curve_dates = vec![
            self.today,
            d(30, Month::July, 2025),
            d(29, Month::August, 2025),
            d(30, Month::September, 2025),
            d(30, Month::December, 2025),
            d(30, Month::March, 2026),
            d(30, Month::June, 2026),
        ];
        let zero_rates = vec![0.0434, 0.0436, 0.0431, 0.0413, 0.0390, 0.0370, 0.0348];
        let mut zero_curve = InterpolatedZeroCurve::with_interpolator(
            curve_dates,
            zero_rates,
            self.dc.clone(),
            Calendar::new(UnitedStates::new(UnitedStatesMarket::SOFR)),
            &Cubic::default(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap();
        zero_curve.enable_extrapolation();
        self.link_forecast_curve(Arc::new(zero_curve));
    }

    fn return_rate_vol_ts(&self) -> Arc<dyn OptionletVolatilityStructure> {
        Arc::new(ConstantOptionletVolatility::new(
            self.today,
            Calendar::new(Target::new()),
            BusinessDayConvention::Following,
            0.05,
            self.dc.clone(),
            VolatilityType::ShiftedLognormal,
            0.0,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_make_leg(
        &self,
        fixing_days: Option<Natural>,
        lockout_days: Natural,
        apply_observation_shift: bool,
        telescopic_value_dates: bool,
        averaging: RateAveragingType,
        gearings: &[Real],
        spreads: &[Spread],
        caps: &[Rate],
        floors: &[Rate],
    ) -> rustingale_core::Result<Leg> {
        let mut leg = OvernightLeg::new(self.leg_schedule.clone(), Arc::clone(&self.sofr))
            .with_notional(self.notional)
            .with_payment_day_counter(self.dc.clone())
            .with_averaging_method(averaging)
            .with_lockout_days(lockout_days)
            .with_observation_shift(apply_observation_shift)
            .with_telescopic_value_dates(telescopic_value_dates);

        if let Some(fd) = fixing_days {
            leg = leg.with_lookback_days(fd);
        }
        if !gearings.is_empty() {
            leg = leg.with_gearings(gearings.to_vec());
        }
        if !spreads.is_empty() {
            leg = leg.with_spreads(spreads.to_vec());
        }
        if !caps.is_empty() {
            leg = leg.with_caps(caps.to_vec());
        }
        if !floors.is_empty() {
            leg = leg.with_floors(floors.to_vec());
        }
        if !caps.is_empty() || !floors.is_empty() {
            let vol = self.return_rate_vol_ts();
            let pricer: Arc<dyn OvernightIndexedCouponPricer> = match averaging {
                RateAveragingType::Compound => Arc::new(
                    BlackCompoundingOvernightIndexedCouponPricer::new(Some(vol), false),
                ),
                RateAveragingType::Simple => Arc::new(
                    BlackAveragingOvernightIndexedCouponPricer::new(Some(vol), false),
                ),
                _ => unreachable!("unhandled RateAveragingType"),
            };
            leg = leg.with_coupon_pricer(pricer);
        }

        leg.build(if telescopic_value_dates {
            Some(self.today)
        } else {
            None
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_leg(
        &self,
        fixing_days: Option<Natural>,
        lockout_days: Natural,
        apply_observation_shift: bool,
        telescopic_value_dates: bool,
        averaging: RateAveragingType,
        gearings: &[Real],
        spreads: &[Spread],
        caps: &[Rate],
        floors: &[Rate],
    ) -> Leg {
        self.try_make_leg(
            fixing_days,
            lockout_days,
            apply_observation_shift,
            telescopic_value_dates,
            averaging,
            gearings,
            spreads,
            caps,
            floors,
        )
        .unwrap()
    }
}

#[test]
fn test_past_coupon_rate() {
    let vars = CommonVars::new();

    // coupon entirely in the past
    let past_coupon = vars.make_coupon(d(18, Month::October, 2021), d(18, Month::November, 2021));

    // expected values here and below come from manual calculations based on past dates and rates
    let expected_rate = 0.000987136104;
    let expected_amount = vars.notional * expected_rate * 31.0 / 360.0;
    check_ois_coupon_result(
        "coupon rate",
        past_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
    check_ois_coupon_result(
        "coupon amount",
        past_coupon.amount(vars.today).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_past_spreaded_coupon_rate() {
    let vars = CommonVars::new();

    // coupon entirely in the past
    let past_coupon = vars.make_spreaded_coupon(
        d(18, Month::October, 2021),
        d(18, Month::November, 2021),
        0.0001,
        true,
    );
    let past_coupon_compounding_spread = vars.make_spreaded_coupon(
        d(18, Month::October, 2021),
        d(18, Month::November, 2021),
        0.0001,
        false,
    );

    // expected values here and below come from manual calculations based on past dates and rates
    let mut expected_rate = 0.0010871445057780704;
    let expected_amount = vars.notional * expected_rate * 31.0 / 360.0;
    check_ois_coupon_result(
        "coupon rate",
        past_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
    check_ois_coupon_result(
        "coupon amount",
        past_coupon.amount(vars.today).unwrap(),
        expected_amount,
        1e-8,
    );

    expected_rate = 0.0010871361040194164;
    check_ois_coupon_result(
        "coupon rate",
        past_coupon_compounding_spread.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
}

#[test]
fn test_current_coupon_rate() {
    let mut vars = CommonVars::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    // coupon partly in the past, today not fixed
    let current_coupon =
        vars.make_coupon(d(10, Month::November, 2021), d(10, Month::December, 2021));

    let mut expected_rate = 0.000926701551;
    let mut expected_amount = vars.notional * expected_rate * 30.0 / 360.0;
    check_ois_coupon_result(
        "coupon rate",
        current_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
    check_ois_coupon_result(
        "coupon amount",
        current_coupon.amount(vars.today).unwrap(),
        expected_amount,
        1e-8,
    );

    // coupon partly in the past, today fixed
    vars.sofr
        .add_fixing(d(23, Month::November, 2021), 0.0007, false)
        .unwrap();

    expected_rate = 0.000916700760;
    expected_amount = vars.notional * expected_rate * 30.0 / 360.0;
    check_ois_coupon_result(
        "coupon rate",
        current_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
    check_ois_coupon_result(
        "coupon amount",
        current_coupon.amount(vars.today).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_future_coupon_rate() {
    let mut vars = CommonVars::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    // coupon entirely in the future
    let future_coupon = vars.make_coupon(d(10, Month::December, 2021), d(10, Month::January, 2022));

    let expected_rate = 0.001000043057;
    let expected_amount = vars.notional * expected_rate * 31.0 / 360.0;
    check_ois_coupon_result(
        "coupon rate",
        future_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
    check_ois_coupon_result(
        "coupon amount",
        future_coupon.amount(vars.today).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_rate_when_today_is_holiday() {
    let mut vars = CommonVars::new();
    let eval_date = d(20, Month::November, 2021);
    vars.today = eval_date;
    vars.link_forecast_curve(flat_rate(
        eval_date,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let coupon = vars.make_coupon(d(10, Month::November, 2021), d(10, Month::December, 2021));

    let expected_rate = 0.000930035180;
    let expected_amount = vars.notional * expected_rate * 30.0 / 360.0;
    check_ois_coupon_result(
        "coupon rate",
        coupon.rate(eval_date).unwrap(),
        expected_rate,
        1e-12,
    );
    check_ois_coupon_result(
        "coupon amount",
        coupon.amount(eval_date).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_accrued_amount_in_the_past() {
    let vars = CommonVars::new();

    let coupon = vars.make_coupon(d(18, Month::October, 2021), d(18, Month::January, 2022));

    let expected_amount = vars.notional * 0.000987136104 * 31.0 / 360.0;
    check_ois_coupon_result(
        "coupon amount",
        coupon
            .accrued_amount(d(18, Month::November, 2021), vars.today)
            .unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_accrued_amount_spanning_today() {
    let mut vars = CommonVars::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    // coupon partly in the past, today not fixed
    let coupon = vars.make_coupon(d(10, Month::November, 2021), d(10, Month::January, 2022));

    let mut expected_amount = vars.notional * 0.000926701551 * 30.0 / 360.0;
    check_ois_coupon_result(
        "coupon amount",
        coupon
            .accrued_amount(d(10, Month::December, 2021), vars.today)
            .unwrap(),
        expected_amount,
        1e-8,
    );

    // coupon partly in the past, today fixed
    vars.sofr
        .add_fixing(d(23, Month::November, 2021), 0.0007, false)
        .unwrap();

    expected_amount = vars.notional * 0.000916700760 * 30.0 / 360.0;
    check_ois_coupon_result(
        "coupon amount",
        coupon
            .accrued_amount(d(10, Month::December, 2021), vars.today)
            .unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_accrued_amount_in_the_future() {
    let mut vars = CommonVars::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    // coupon entirely in the future
    let coupon = vars.make_coupon(d(10, Month::December, 2021), d(10, Month::March, 2022));

    let accrual_date = d(10, Month::January, 2022);
    let expected_rate = 0.001000043057;
    let expected_amount = vars.notional * expected_rate * 31.0 / 360.0;
    check_ois_coupon_result(
        "coupon amount",
        coupon.accrued_amount(accrual_date, vars.today).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_accrued_amount_on_past_holiday() {
    let vars = CommonVars::new();

    // coupon entirely in the past
    let coupon = vars.make_coupon(d(18, Month::October, 2021), d(18, Month::January, 2022));

    let accrual_date = d(13, Month::November, 2021);
    let expected_amount = vars.notional * 0.000074724810;
    check_ois_coupon_result(
        "coupon amount",
        coupon.accrued_amount(accrual_date, vars.today).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_accrued_amount_on_future_holiday() {
    let mut vars = CommonVars::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    // coupon entirely in the future
    let coupon = vars.make_coupon(d(10, Month::December, 2021), d(10, Month::March, 2022));

    let accrual_date = d(15, Month::January, 2022);
    let expected_amount = vars.notional * 0.000100005012;
    check_ois_coupon_result(
        "coupon amount",
        coupon.accrued_amount(accrual_date, vars.today).unwrap(),
        expected_amount,
        1e-8,
    );
}

#[test]
fn test_past_coupon_rate_with_lookback() {
    let vars = CommonVars::new();

    // coupon entirely in the past with lookback period
    // https://www.newyorkfed.org/medialibrary/Microsites/arrc/files/2020/ARRC-BWLG-Examples-Other-Lookback-Options.xlsx
    let past_coupon = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(15, Month::July, 2019),
            Some(5),
            0,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let expected_rate = 0.024781644454;
    check_ois_coupon_result(
        "coupon rate",
        past_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
}

#[test]
fn test_past_coupon_rate_with_lookback_and_observation_shift() {
    let vars = CommonVars::new();

    let past_coupon = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            Some(5),
            0,
            true,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let expected_rate = 0.024603611707;
    check_ois_coupon_result(
        "coupon rate",
        past_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
}

#[test]
fn test_past_coupon_rate_with_lockout() {
    let vars = CommonVars::new();

    let coupon_with_lockout = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            None,
            3,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let fixing_dates = coupon_with_lockout.fixing_dates();
    let n = fixing_dates.len();

    let expected_lockout_date = d(25, Month::July, 2019);
    assert_eq!(fixing_dates[n - 4], expected_lockout_date, "lockout date");
    assert_eq!(
        fixing_dates[n - 3],
        expected_lockout_date,
        "day T - 2 fixing"
    );
    assert_eq!(
        fixing_dates[n - 2],
        expected_lockout_date,
        "day T - 1 fixing"
    );
    assert_eq!(fixing_dates[n - 1], expected_lockout_date, "day T fixing");
}

#[test]
fn test_past_coupon_rate_with_lookback_observation_shift_and_lockout() {
    let vars = CommonVars::new();

    let past_coupon = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            Some(5),
            3,
            true,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let expected_rate = 0.024693783702;
    check_ois_coupon_result(
        "coupon rate",
        past_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
}

#[test]
fn test_incorrect_number_of_lockout_days() {
    let vars = CommonVars::new();

    let coupon_without_lockout =
        vars.make_coupon(d(1, Month::July, 2019), d(31, Month::July, 2019));
    let number_of_fixings = coupon_without_lockout.fixing_dates().len() as Natural;

    // Lockout days equal to the number of daily fixings
    assert!(
        vars.try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            None,
            number_of_fixings,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // Negative number of lockout days (wraps to Natural::MAX as in C++ Natural(-1))
    assert!(
        vars.try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            None,
            Natural::MAX,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
}

#[test]
fn test_future_coupon_rate_with_lookback() {
    let mut vars = CommonVars::with_eval_date(d(12, Month::March, 2019));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0250,
        DayCounter::new(Actual360::new()),
    ));

    let coupon_8_july = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(8, Month::July, 2019),
            Some(5),
            0,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    let expected_rate_8_july = 0.0250050849311315;
    check_ois_coupon_result(
        "coupon rate",
        coupon_8_july.rate(vars.today).unwrap(),
        expected_rate_8_july,
        1e-12,
    );

    let coupon_15_july = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(15, Month::July, 2019),
            Some(5),
            0,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    let expected_rate_15_july = 0.0250118464503275;
    check_ois_coupon_result(
        "coupon rate",
        coupon_15_july.rate(vars.today).unwrap(),
        expected_rate_15_july,
        1e-12,
    );
}

#[test]
fn test_future_coupon_rate_with_lookback_and_observation_shift() {
    let mut vars = CommonVars::with_eval_date(d(12, Month::March, 2019));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0250,
        DayCounter::new(Actual360::new()),
    ));

    let future_coupon = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(8, Month::July, 2019),
            Some(5),
            0,
            true,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    let expected_rate = 0.025003472543756455;
    check_ois_coupon_result(
        "coupon rate",
        future_coupon.rate(vars.today).unwrap(),
        expected_rate,
        1e-12,
    );
}

#[test]
fn test_future_coupon_rate_with_lookout() {
    let mut vars = CommonVars::with_eval_date(d(12, Month::March, 2019));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0250,
        DayCounter::new(Actual360::new()),
    ));

    let coupon_15_july = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(15, Month::July, 2019),
            None,
            2,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let lockout_fixing = vars
        .sofr
        .fixing(d(10, Month::July, 2019), vars.today, false)
        .unwrap();
    let curve = vars.forecast_curve.as_ref().unwrap();
    let expected_rate_15_july = (curve.discount(d(1, Month::July, 2019), false).unwrap()
        / curve.discount(d(11, Month::July, 2019), false).unwrap()
        * (1.0 + 1.0 / 360.0 * lockout_fixing)
        * (1.0 + 3.0 / 360.0 * lockout_fixing)
        - 1.0)
        * 360.0
        / 14.0;

    check_ois_coupon_result(
        "coupon rate",
        coupon_15_july.rate(vars.today).unwrap(),
        expected_rate_15_july,
        1e-12,
    );
}

#[test]
fn test_partially_accrued_amount_of_future_coupon_with_lookout() {
    let mut vars = CommonVars::with_eval_date(d(12, Month::March, 2019));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0250,
        DayCounter::new(Actual360::new()),
    ));

    let coupon_15_july = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(15, Month::July, 2019),
            None,
            2,
            false,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let lockout_fixing = vars
        .sofr
        .fixing(d(10, Month::July, 2019), vars.today, false)
        .unwrap();
    let curve = vars.forecast_curve.as_ref().unwrap();
    let expected_rate_15_july = (curve.discount(d(1, Month::July, 2019), false).unwrap()
        / curve.discount(d(11, Month::July, 2019), false).unwrap()
        * (1.0 + 1.0 / 360.0 * lockout_fixing)
        * (1.0 + 2.0 / 360.0 * lockout_fixing)
        - 1.0)
        * 360.0
        / 13.0;

    let expected_accrued_amount = coupon_15_july.nominal()
        * coupon_15_july.accrued_period(d(14, Month::July, 2019))
        * expected_rate_15_july;

    check_ois_coupon_result(
        "accrued amount",
        coupon_15_july
            .accrued_amount(d(14, Month::July, 2019), vars.today)
            .unwrap(),
        expected_accrued_amount,
        1e-12,
    );
}

#[test]
fn test_telescopic_formula_when_lookback_with_observation_shift_and_no_index_fixing_delay() {
    let mut vars = CommonVars::with_eval_date(d(12, Month::March, 2019));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0250,
        DayCounter::new(Actual360::new()),
    ));

    let coupon_15_july = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(15, Month::July, 2019),
            Some(3),
            0,
            true,
            false,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let actual_rate = coupon_15_july.rate(vars.today).unwrap();

    let coupon_15_july_telescopic = vars
        .try_make_coupon(
            d(1, Month::July, 2019),
            d(15, Month::July, 2019),
            Some(3),
            0,
            true,
            true,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    check_ois_coupon_result(
        "telescopic value dates coupon rate",
        actual_rate,
        coupon_15_july_telescopic.rate(vars.today).unwrap(),
        1e-12,
    );

    let curve = vars.forecast_curve.as_ref().unwrap();
    let expected_rate_telescopic_series =
        (curve.discount(d(26, Month::June, 2019), false).unwrap()
            / curve.discount(d(10, Month::July, 2019), false).unwrap()
            - 1.0)
            * 360.0
            / 14.0;

    check_ois_coupon_result(
        "coupon rate using telescopic formula",
        actual_rate,
        expected_rate_telescopic_series,
        1e-12,
    );

    let fixing_dates = coupon_15_july.fixing_dates();
    let dts = coupon_15_july.dt();
    let n = fixing_dates.len();

    let mut expected_rate_iterative_formula = 1.0;
    for i in 0..n {
        expected_rate_iterative_formula *= 1.0
            + dts[i]
                * coupon_15_july
                    .index()
                    .fixing(fixing_dates[i], vars.today, false)
                    .unwrap();
    }
    expected_rate_iterative_formula -= 1.0;
    expected_rate_iterative_formula /= coupon_15_july.accrual_period();

    check_ois_coupon_result(
        "coupon rate using iterative formula",
        actual_rate,
        expected_rate_iterative_formula,
        1e-12,
    );
}

#[test]
fn test_error_when_telescopic_value_dates_enforced_with_lookback() {
    let vars = CommonVars::new();

    assert!(
        vars.try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            Some(2),
            0,
            false,
            true,
            RateAveragingType::Compound,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
}

#[test]
fn test_error_when_lookback_or_lockout_applied_for_simple_averaging() {
    let vars = CommonVars::new();

    assert!(
        vars.try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            Some(2),
            0,
            false,
            false,
            RateAveragingType::Simple,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    assert!(
        vars.try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            None,
            2,
            false,
            false,
            RateAveragingType::Simple,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    assert!(
        vars.try_make_coupon(
            d(1, Month::July, 2019),
            d(31, Month::July, 2019),
            None,
            0,
            true,
            false,
            RateAveragingType::Simple,
            None,
            10000.0,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
}

#[test]
fn test_black_overnight_indexed_coupon_pricer_caplet_floorlet() {
    let vars = BlackONPricerVars::new();
    let start = d(1, Month::July, 2035);
    let end = d(1, Month::October, 2035);

    // Vanilla
    let vanilla_coupon = vars.make_base_coupon(start, end, RateAveragingType::Compound);
    let mut expected_rate = vanilla_coupon.rate(vars.today).unwrap();

    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(
        BlackCompoundingOvernightIndexedCouponPricer::new(Some(Arc::clone(&vars.vol)), false),
    );
    vanilla_coupon
        .set_pricer(Some(Arc::clone(&pricer)))
        .unwrap();

    let mut rate = vanilla_coupon.rate(vars.today).unwrap();
    check_ois_coupon_result("Base Rate", rate, expected_rate, 1e-8);

    // Caplet
    let cap = 0.045;
    let capped_coupon = vars.make_coupon(start, end, Some(cap), None, RateAveragingType::Compound);
    capped_coupon.set_pricer(Some(Arc::clone(&pricer))).unwrap();

    rate = capped_coupon.rate(vars.today).unwrap();
    expected_rate = 0.036862168;
    assert!(rate <= cap + 1e-8, "Should not exceed cap: {rate} vs {cap}");
    check_ois_coupon_result("Capped Rate", rate, expected_rate, 1e-8);

    // Floorlet
    let floor = 0.035;
    let floored_coupon =
        vars.make_coupon(start, end, None, Some(floor), RateAveragingType::Compound);
    floored_coupon
        .set_pricer(Some(Arc::clone(&pricer)))
        .unwrap();

    rate = floored_coupon.rate(vars.today).unwrap();
    expected_rate = 0.04281620;
    assert!(
        rate >= floor - 1e-8,
        "Should not be below floor: {rate} vs {floor}"
    );
    check_ois_coupon_result("Floored Rate", rate, expected_rate, 1e-8);

    // Capped and Floored
    let capped_floored_coupon = vars.make_coupon(
        start,
        end,
        Some(cap),
        Some(floor),
        RateAveragingType::Compound,
    );
    capped_floored_coupon.set_pricer(Some(pricer)).unwrap();

    rate = capped_floored_coupon.rate(vars.today).unwrap();
    expected_rate = 0.039473179;
    assert!(rate <= cap + 1e-8 && rate >= floor - 1e-8);
    check_ois_coupon_result("Capped and Floored Rate", rate, expected_rate, 1e-8);
}

#[test]
fn test_black_average_on_indexed_coupon_pricer_caplet_floorlet() {
    let vars = BlackONPricerVars::new();
    let start = d(1, Month::July, 2035);
    let end = d(1, Month::October, 2035);

    // Vanilla
    let vanilla_coupon = vars.make_base_coupon(start, end, RateAveragingType::Simple);
    let mut expected_rate = vanilla_coupon.rate(vars.today).unwrap();

    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(
        BlackAveragingOvernightIndexedCouponPricer::new(Some(Arc::clone(&vars.vol)), false),
    );
    vanilla_coupon
        .set_pricer(Some(Arc::clone(&pricer)))
        .unwrap();

    let mut rate = vanilla_coupon.rate(vars.today).unwrap();
    check_ois_coupon_result("Base Rate", rate, expected_rate, 1e-8);

    // Caplet
    let cap = 0.045;
    let capped_coupon = vars.make_coupon(start, end, Some(cap), None, RateAveragingType::Simple);
    capped_coupon.set_pricer(Some(Arc::clone(&pricer))).unwrap();

    rate = capped_coupon.rate(vars.today).unwrap();
    expected_rate = 0.036745802;
    assert!(rate <= cap + 1e-8);
    check_ois_coupon_result("Capped Rate", rate, expected_rate, 1e-8);

    // Floorlet
    let floor = 0.035;
    let floored_coupon = vars.make_coupon(start, end, None, Some(floor), RateAveragingType::Simple);
    floored_coupon
        .set_pricer(Some(Arc::clone(&pricer)))
        .unwrap();

    rate = floored_coupon.rate(vars.today).unwrap();
    expected_rate = 0.042671405;
    assert!(rate >= floor - 1e-8);
    check_ois_coupon_result("Capped Rate", rate, expected_rate, 1e-8);

    // Capped and Floored
    let capped_floored_coupon = vars.make_coupon(
        start,
        end,
        Some(cap),
        Some(floor),
        RateAveragingType::Simple,
    );
    capped_floored_coupon.set_pricer(Some(pricer)).unwrap();

    rate = capped_floored_coupon.rate(vars.today).unwrap();
    expected_rate = 0.039412858;
    assert!(rate <= cap + 1e-8 && rate >= floor - 1e-8);
    check_ois_coupon_result("Capped and Floored Rate", rate, expected_rate, 1e-8);
}

#[test]
fn test_black_on_pricer_consistency_with_no_vol() {
    let mut vars = BlackONPricerVars::new();
    vars.vol = Arc::new(ConstantOptionletVolatility::new(
        vars.today,
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        0.0,
        vars.dc.clone(),
        VolatilityType::ShiftedLognormal,
        0.0,
    ));
    let start = d(1, Month::July, 2035);
    let end = d(1, Month::October, 2035);

    let capped_floored_coupon = vars.make_coupon(
        start,
        end,
        Some(0.045),
        Some(0.035),
        RateAveragingType::Compound,
    );
    let black_pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(
        BlackCompoundingOvernightIndexedCouponPricer::new(Some(Arc::clone(&vars.vol)), false),
    );
    capped_floored_coupon
        .set_pricer(Some(Arc::clone(&black_pricer)))
        .unwrap();
    let black_rate = capped_floored_coupon.rate(vars.today).unwrap();

    // Compare with standard compounding pricer
    let base_on_coupon = vars.make_base_coupon(start, end, RateAveragingType::Compound);
    base_on_coupon
        .set_pricer(Some(Arc::new(
            CompoundingOvernightIndexedCouponPricer::new(None, false),
        )))
        .unwrap();
    let mut vanilla_rate = base_on_coupon.rate(vars.today).unwrap();

    check_ois_coupon_result("Zero capped coupon rate", black_rate, vanilla_rate, 1e-10);

    base_on_coupon.set_pricer(Some(black_pricer)).unwrap();
    vanilla_rate = base_on_coupon.rate(vars.today).unwrap();
    check_ois_coupon_result(
        "Zero capped coupon rate (same pricer)",
        black_rate,
        vanilla_rate,
        1e-10,
    );
}

#[test]
fn test_black_on_averaging_pricer_consistency_with_no_vol() {
    let mut vars = BlackONPricerVars::new();
    vars.vol = Arc::new(ConstantOptionletVolatility::new(
        vars.today,
        Calendar::new(Target::new()),
        BusinessDayConvention::Following,
        0.0,
        vars.dc.clone(),
        VolatilityType::ShiftedLognormal,
        0.0,
    ));
    let start = d(1, Month::July, 2035);
    let end = d(1, Month::October, 2035);

    let capped_floored_coupon = vars.make_coupon(
        start,
        end,
        Some(0.045),
        Some(0.035),
        RateAveragingType::Simple,
    );
    let black_pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(
        BlackAveragingOvernightIndexedCouponPricer::new(Some(Arc::clone(&vars.vol)), false),
    );
    capped_floored_coupon
        .set_pricer(Some(Arc::clone(&black_pricer)))
        .unwrap();
    let black_rate = capped_floored_coupon.rate(vars.today).unwrap();

    // Compare with standard averaging pricer
    let base_on_coupon = vars.make_base_coupon(start, end, RateAveragingType::Simple);
    base_on_coupon
        .set_pricer(Some(Arc::new(
            ArithmeticAveragedOvernightIndexedCouponPricer::new(false),
        )))
        .unwrap();
    let mut vanilla_rate = base_on_coupon.rate(vars.today).unwrap();

    check_ois_coupon_result("Zero capped coupon rate", black_rate, vanilla_rate, 1e-10);

    base_on_coupon.set_pricer(Some(black_pricer)).unwrap();
    vanilla_rate = base_on_coupon.rate(vars.today).unwrap();
    check_ois_coupon_result(
        "Zero capped coupon rate (same pricer)",
        black_rate,
        vanilla_rate,
        1e-10,
    );
}

#[test]
fn test_overnight_leg_basic_functionality() {
    let mut vars = CommonVarsONLeg::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let leg = vars.make_leg(
        None,
        0,
        false,
        false,
        RateAveragingType::Compound,
        &[],
        &[],
        &[],
        &[],
    );

    assert_eq!(leg.len(), 4);

    for cf in &leg {
        let ois_coupon = cf.as_any().downcast_ref::<OvernightIndexedCoupon>();
        assert!(ois_coupon.is_some());
        if let Some(ois) = ois_coupon {
            assert_eq!(ois.nominal(), vars.notional);
            assert_eq!(ois.averaging_method(), RateAveragingType::Compound);
            assert_eq!(ois.lockout_days(), 0);
            assert!(!ois.apply_observation_shift());
        }
    }
}

#[test]
fn test_overnight_leg_with_lookback() {
    let mut vars = CommonVarsONLeg::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let lookback_days = 5;
    let leg = vars.make_leg(
        Some(lookback_days),
        0,
        false,
        false,
        RateAveragingType::Compound,
        &[],
        &[],
        &[],
        &[],
    );

    for cf in &leg {
        let ois_coupon = cf.as_any().downcast_ref::<OvernightIndexedCoupon>();
        assert!(ois_coupon.is_some());
        if let Some(ois) = ois_coupon {
            assert!(
                ois.fixing_days() == lookback_days
                    || ois.fixing_days() == ois.index().fixing_days()
            );
        }
    }
}

#[test]
fn test_overnight_leg_with_lockout() {
    let mut vars = CommonVarsONLeg::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let lockout_days = 3;
    let leg = vars.make_leg(
        None,
        lockout_days,
        false,
        false,
        RateAveragingType::Compound,
        &[],
        &[],
        &[],
        &[],
    );

    for cf in &leg {
        let ois_coupon = cf.as_any().downcast_ref::<OvernightIndexedCoupon>();
        assert!(ois_coupon.is_some());
        if let Some(ois) = ois_coupon {
            assert_eq!(ois.lockout_days(), lockout_days);
        }
    }
}

#[test]
fn test_overnight_leg_with_observation_shift() {
    let mut vars = CommonVarsONLeg::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let leg = vars.make_leg(
        None,
        0,
        true,
        false,
        RateAveragingType::Compound,
        &[],
        &[],
        &[],
        &[],
    );

    for cf in &leg {
        let ois_coupon = cf.as_any().downcast_ref::<OvernightIndexedCoupon>();
        assert!(ois_coupon.is_some());
        if let Some(ois) = ois_coupon {
            assert!(ois.apply_observation_shift());
        }
    }
}

#[test]
fn test_overnight_leg_with_gearings_and_spreads() {
    let mut vars = CommonVarsONLeg::new();
    vars.setup_forecast_curve();

    let gearings = vec![1.0, 1.25, 2.0, 0.5];
    let spreads = vec![0.0001, 0.0001, 0.0002, 0.0002];

    let leg = vars.make_leg(
        None,
        0,
        false,
        false,
        RateAveragingType::Compound,
        &gearings,
        &spreads,
        &[],
        &[],
    );

    assert_eq!(leg.len(), 4);

    for (i, cf) in leg.iter().enumerate() {
        let ois_coupon = cf.as_any().downcast_ref::<OvernightIndexedCoupon>();
        assert!(ois_coupon.is_some());
        if let Some(ois) = ois_coupon {
            check_close_pct("gearing", ois.gearing(), gearings[i], 1e-12);
            check_close_pct("spread", ois.spread(), spreads[i], 1e-12);
        }
    }
}

#[test]
fn test_overnight_leg_npv() {
    let mut vars = CommonVarsONLeg::new();
    vars.setup_forecast_curve();

    let leg = vars.make_leg(
        None,
        3,
        false,
        true,
        RateAveragingType::Compound,
        &[],
        &[],
        &[],
        &[],
    );

    let discount_curve = flat_rate(vars.today, 0.0015, DayCounter::new(Actual360::new()));

    let expected_npv = 34883.949669756257;
    let mut npv = 0.0;
    for cf in &leg {
        npv += cf.amount(vars.today).unwrap() * discount_curve.discount(cf.date(), false).unwrap();
    }

    check_ois_coupon_result("OvernightLeg NPV", npv, expected_npv, 1e-8);
}

#[test]
fn test_overnight_leg_with_caps_and_floors() {
    let mut vars = CommonVarsONLeg::new();
    vars.setup_forecast_curve();
    let discount_curve = flat_rate(vars.today, 0.0015, DayCounter::new(Actual360::new()));

    let caps = vec![0.0435, 0.0435, 0.04, 0.04];
    let floors = vec![0.025, 0.025, 0.025, 0.025];

    let leg = vars.make_leg(
        None,
        0,
        false,
        false,
        RateAveragingType::Compound,
        &[],
        &[],
        &caps,
        &floors,
    );

    assert_eq!(leg.len(), 4);

    let expected_npv = 34648.328606210489;
    let mut npv = 0.0;

    for (i, cf) in leg.iter().enumerate() {
        let cf_coupon = cf
            .as_any()
            .downcast_ref::<CappedFlooredOvernightIndexedCoupon>()
            .unwrap();
        check_close_pct("cap", cf_coupon.cap().unwrap(), caps[i], 1e-12);
        check_close_pct("floor", cf_coupon.floor().unwrap(), floors[i], 1e-12);
        assert!(cf_coupon.is_capped());
        assert!(cf_coupon.is_floored());
        npv += cf_coupon.amount(vars.today).unwrap()
            * discount_curve.discount(cf_coupon.date(), false).unwrap();
    }

    check_ois_coupon_result("Capped-Floored OvernightLeg NPV", npv, expected_npv, 1e-8);
}

#[test]
fn test_overnight_leg_simple_averaging() {
    let mut vars = CommonVarsONLeg::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let leg = vars.make_leg(
        None,
        0,
        false,
        false,
        RateAveragingType::Simple,
        &[],
        &[],
        &[],
        &[],
    );

    for cf in &leg {
        let ois_coupon = cf.as_any().downcast_ref::<OvernightIndexedCoupon>();
        assert!(ois_coupon.is_some());
        if let Some(ois) = ois_coupon {
            assert_eq!(ois.averaging_method(), RateAveragingType::Simple);
        }
    }
}

#[test]
fn test_overnight_leg_error_conditions() {
    let mut vars = CommonVarsONLeg::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    // lookback with simple averaging throws an error
    assert!(
        vars.try_make_leg(
            Some(5),
            0,
            false,
            false,
            RateAveragingType::Simple,
            &[],
            &[],
            &[],
            &[],
        )
        .is_err()
    );

    // lockout with simple averaging throws an error
    assert!(
        vars.try_make_leg(
            None,
            3,
            false,
            false,
            RateAveragingType::Simple,
            &[],
            &[],
            &[],
            &[],
        )
        .is_err()
    );

    // observation shift with simple averaging throws an error
    assert!(
        vars.try_make_leg(
            None,
            0,
            true,
            false,
            RateAveragingType::Simple,
            &[],
            &[],
            &[],
            &[],
        )
        .is_err()
    );
}

#[test]
fn test_overnight_coupon_amount_rounding() {
    let mut vars = CommonVars::new();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0010,
        DayCounter::new(Actual360::new()),
    ));

    let unrounded = vars.make_coupon(d(10, Month::December, 2021), d(10, Month::January, 2022));

    let rounded = OvernightIndexedCoupon::new(
        d(10, Month::January, 2022),
        vars.notional,
        d(10, Month::December, 2021),
        d(10, Month::January, 2022),
        Arc::clone(&vars.sofr),
        1.0,
        0.0,
        None,
        None,
        None,
        false,
        None,
        RateAveragingType::Compound,
        None,
        0,
        false,
        false,
        None,
        None,
        None,
        Some(5), // rounding precision
    )
    .unwrap();

    let rounded_rate = Rounding::closest(5).round(unrounded.rate(vars.today).unwrap());
    let expected_amount = vars.notional * rounded_rate * unrounded.accrual_period();

    assert_ne!(
        rounded.amount(vars.today).unwrap(),
        unrounded.amount(vars.today).unwrap()
    );
    check_close_pct(
        "rounded amount",
        rounded.amount(vars.today).unwrap(),
        expected_amount,
        1e-10,
    );
}

#[test]
fn test_overnight_indexed_coupon_payment_before_accrual_end() {
    let accrual_start = d(18, Month::September, 2025);
    let h = flat_rate(accrual_start, 0.05, DayCounter::new(Actual365Fixed::new()));
    let estr = Arc::new(Estr::with_forwarding(Some(h)).into_overnight());

    let cal = Calendar::new(WeekendsOnly::new());
    let accrual_end = cal
        .advance_period(
            accrual_start,
            Period::new(6, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let payment_date = cal
        .advance_period(
            accrual_end,
            Period::new(-1, TimeUnit::Days),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    assert!(
        OvernightIndexedCoupon::new(
            payment_date,
            1.0,
            accrual_start,
            accrual_end,
            estr,
            1.0,
            0.0,
            None,
            None,
            None,
            false,
            None,
            RateAveragingType::Compound,
            None,
            0,
            false,
            false,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_interest_calculated_accrual_date_fixing_holiday() {
    struct TestCase {
        start_date: Date,
        end_date: Date,
        split_at: Date,
    }
    let mut vars = CommonVars::with_eval_date(d(19, Month::April, 2023));
    let fixing_cal = vars.sofr.fixing_calendar();
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0432,
        DayCounter::new(Actual360::new()),
    ));

    let sch = MakeSchedule::new()
        .from(d(15, Month::October, 2021))
        .to(d(14, Month::April, 2023))
        .with_tenor(Period::new(1, TimeUnit::Days))
        .with_calendar(fixing_cal.clone())
        .with_convention(vars.sofr.business_day_convention())
        .forwards()
        .build()
        .unwrap();
    let past_dates = sch.dates().to_vec();
    let past_rates = vec![0.048; past_dates.len()];
    vars.sofr.clear_fixings().unwrap();
    vars.sofr
        .add_fixings(&past_dates, &past_rates, false)
        .unwrap();

    let dc = vars.sofr.day_counter().clone();
    let cases = [
        // fixed
        TestCase {
            start_date: d(15, Month::October, 2021),
            end_date: d(17, Month::April, 2023),
            split_at: d(15, Month::April, 2022),
        },
        // forward
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(20, Month::April, 2026),
            split_at: d(18, Month::April, 2025),
        },
    ];
    let compound_factor = |rate: Rate, year_fraction: Real| 1.0 + rate * year_fraction;
    let pay_date = |end_date: Date| {
        fixing_cal
            .advance(
                end_date,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    };

    for tc in &cases {
        assert!(fixing_cal.is_holiday(tc.split_at));
        let make_cpn = |pay_d: Date, start_d: Date, end_d: Date| {
            OvernightIndexedCoupon::new(
                pay_d,
                10_000_000.0,
                start_d,
                end_d,
                Arc::clone(&vars.sofr),
                1.0,
                0.0,
                None,
                None,
                None,
                false,
                None,
                RateAveragingType::Compound,
                None,
                0,
                false,
                false,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        };
        let cpn_total = make_cpn(pay_date(tc.end_date), tc.start_date, tc.end_date);
        let cpn_left = make_cpn(pay_date(tc.split_at), tc.start_date, tc.split_at);
        let cpn_right = make_cpn(cpn_total.date(), tc.split_at, tc.end_date);

        let compounded = compound_factor(
            cpn_left.rate(vars.today).unwrap(),
            cpn_left.accrual_period(),
        ) * compound_factor(
            cpn_right.rate(vars.today).unwrap(),
            cpn_right.accrual_period(),
        );
        let total = compound_factor(
            cpn_total.rate(vars.today).unwrap(),
            cpn_total.accrual_period(),
        );

        let value_date = fixing_cal.adjust(tc.split_at, BusinessDayConvention::Preceding);
        let maturity_date = fixing_cal.adjust(tc.split_at, BusinessDayConvention::Following);
        let fixing = vars.sofr.fixing(value_date, vars.today, false).unwrap();

        let adjustment = compound_factor(fixing, dc.year_fraction(value_date, maturity_date))
            / compound_factor(fixing, dc.year_fraction(value_date, tc.split_at))
            / compound_factor(fixing, dc.year_fraction(tc.split_at, maturity_date));
        check_ois_coupon_result("compound factor", compounded * adjustment, total, 1e-12);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_interest_calculated_accrual_date_fixing_holiday_accruals() {
    struct TestCase {
        start_date: Date,
        end_date: Date,
        lookback_days: Natural,
        obs_shift: bool,
        lockout_days: Natural,
        day_counter: Option<DayCounter>,
        telescopic_lower_cut: Option<Date>,
        telescopic_upper_cut: Option<Date>,
        accruals: Vec<(Date, Real)>,
    }
    let mut vars = CommonVars::with_eval_date(d(29, Month::May, 2025));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.0433,
        DayCounter::new(Actual360::new()),
    ));

    let past_dates = vec![
        d(10, Month::October, 2024),
        d(11, Month::October, 2024),
        d(15, Month::October, 2024),
        d(16, Month::October, 2024),
        d(17, Month::October, 2024),
        d(18, Month::October, 2024),
        d(21, Month::October, 2024),
        d(22, Month::October, 2024),
        d(23, Month::October, 2024),
        d(24, Month::October, 2024),
        d(25, Month::October, 2024),
        d(28, Month::October, 2024),
        d(29, Month::October, 2024),
        d(30, Month::October, 2024),
        d(31, Month::October, 2024),
        d(1, Month::November, 2024),
        d(4, Month::November, 2024),
        d(5, Month::November, 2024),
        d(6, Month::November, 2024),
        d(7, Month::November, 2024),
        d(8, Month::November, 2024),
        d(12, Month::November, 2024),
        d(13, Month::November, 2024),
        d(14, Month::November, 2024),
        d(15, Month::November, 2024),
        d(18, Month::November, 2024),
        d(19, Month::November, 2024),
        d(20, Month::November, 2024),
        d(21, Month::November, 2024),
        d(22, Month::November, 2024),
        d(25, Month::November, 2024),
        d(26, Month::November, 2024),
        d(27, Month::November, 2024),
        d(29, Month::November, 2024),
        d(2, Month::December, 2024),
        d(3, Month::December, 2024),
        d(4, Month::December, 2024),
        d(5, Month::December, 2024),
        d(6, Month::December, 2024),
        d(9, Month::December, 2024),
        d(10, Month::December, 2024),
        d(11, Month::December, 2024),
        d(12, Month::December, 2024),
        d(13, Month::December, 2024),
        d(16, Month::December, 2024),
        d(17, Month::December, 2024),
        d(18, Month::December, 2024),
        d(19, Month::December, 2024),
        d(20, Month::December, 2024),
        d(23, Month::December, 2024),
        d(24, Month::December, 2024),
        d(26, Month::December, 2024),
        d(27, Month::December, 2024),
        d(30, Month::December, 2024),
        d(31, Month::December, 2024),
        d(2, Month::January, 2025),
        d(3, Month::January, 2025),
        d(6, Month::January, 2025),
        d(7, Month::January, 2025),
        d(8, Month::January, 2025),
        d(9, Month::January, 2025),
        d(10, Month::January, 2025),
        d(13, Month::January, 2025),
        d(14, Month::January, 2025),
        d(15, Month::January, 2025),
        d(16, Month::January, 2025),
        d(17, Month::January, 2025),
        d(21, Month::January, 2025),
        d(22, Month::January, 2025),
        d(23, Month::January, 2025),
        d(24, Month::January, 2025),
        d(27, Month::January, 2025),
        d(28, Month::January, 2025),
        d(29, Month::January, 2025),
        d(30, Month::January, 2025),
        d(31, Month::January, 2025),
        d(3, Month::February, 2025),
        d(4, Month::February, 2025),
        d(5, Month::February, 2025),
        d(6, Month::February, 2025),
        d(7, Month::February, 2025),
        d(10, Month::February, 2025),
        d(11, Month::February, 2025),
        d(12, Month::February, 2025),
        d(13, Month::February, 2025),
        d(14, Month::February, 2025),
        d(18, Month::February, 2025),
        d(19, Month::February, 2025),
        d(20, Month::February, 2025),
        d(21, Month::February, 2025),
        d(24, Month::February, 2025),
        d(25, Month::February, 2025),
        d(26, Month::February, 2025),
        d(27, Month::February, 2025),
        d(28, Month::February, 2025),
        d(3, Month::March, 2025),
        d(4, Month::March, 2025),
        d(5, Month::March, 2025),
        d(6, Month::March, 2025),
        d(7, Month::March, 2025),
        d(10, Month::March, 2025),
        d(11, Month::March, 2025),
        d(12, Month::March, 2025),
        d(13, Month::March, 2025),
        d(14, Month::March, 2025),
        d(17, Month::March, 2025),
        d(18, Month::March, 2025),
        d(19, Month::March, 2025),
        d(20, Month::March, 2025),
        d(21, Month::March, 2025),
        d(24, Month::March, 2025),
        d(25, Month::March, 2025),
        d(26, Month::March, 2025),
        d(27, Month::March, 2025),
        d(28, Month::March, 2025),
        d(31, Month::March, 2025),
        d(1, Month::April, 2025),
        d(2, Month::April, 2025),
        d(3, Month::April, 2025),
        d(4, Month::April, 2025),
        d(7, Month::April, 2025),
        d(8, Month::April, 2025),
        d(9, Month::April, 2025),
        d(10, Month::April, 2025),
        d(11, Month::April, 2025),
        d(14, Month::April, 2025),
        d(15, Month::April, 2025),
        d(16, Month::April, 2025),
        d(17, Month::April, 2025),
        d(21, Month::April, 2025),
        d(22, Month::April, 2025),
        d(23, Month::April, 2025),
        d(24, Month::April, 2025),
        d(25, Month::April, 2025),
        d(28, Month::April, 2025),
        d(29, Month::April, 2025),
        d(30, Month::April, 2025),
        d(1, Month::May, 2025),
        d(2, Month::May, 2025),
        d(5, Month::May, 2025),
        d(6, Month::May, 2025),
        d(7, Month::May, 2025),
        d(8, Month::May, 2025),
        d(9, Month::May, 2025),
        d(12, Month::May, 2025),
        d(13, Month::May, 2025),
        d(14, Month::May, 2025),
        d(15, Month::May, 2025),
        d(16, Month::May, 2025),
        d(19, Month::May, 2025),
        d(20, Month::May, 2025),
        d(21, Month::May, 2025),
        d(22, Month::May, 2025),
        d(23, Month::May, 2025),
        d(27, Month::May, 2025),
        d(28, Month::May, 2025),
        d(29, Month::May, 2025),
    ];

    let past_rates = vec![
        0.0482, 0.0481, 0.0486, 0.0486, 0.0485, 0.0484, 0.0482, 0.0483, 0.0483, 0.0483, 0.0483,
        0.0482, 0.0482, 0.0481, 0.049, 0.0486, 0.0482, 0.0482, 0.0481, 0.0482, 0.046, 0.046,
        0.0459, 0.0458, 0.0457, 0.0457, 0.0457, 0.0456, 0.0457, 0.0457, 0.0458, 0.0458, 0.0457,
        0.0459, 0.0464, 0.0464, 0.0459, 0.0459, 0.046, 0.0463, 0.0464, 0.0462, 0.0462, 0.046,
        0.0465, 0.0462, 0.0457, 0.043, 0.043, 0.0431, 0.044, 0.0453, 0.0446, 0.0437, 0.0449, 0.044,
        0.0431, 0.0427, 0.0427, 0.0429, 0.043, 0.043, 0.0429, 0.0428, 0.0428, 0.0429, 0.0429,
        0.0429, 0.043, 0.0435, 0.0434, 0.0434, 0.0435, 0.0435, 0.0436, 0.0438, 0.0435, 0.0433,
        0.0433, 0.0436, 0.0435, 0.0435, 0.0434, 0.0432, 0.0433, 0.0433, 0.0437, 0.0435, 0.0433,
        0.0434, 0.0434, 0.0433, 0.0433, 0.0436, 0.0439, 0.0433, 0.0433, 0.0434, 0.0435, 0.0434,
        0.0433, 0.0432, 0.0431, 0.043, 0.043, 0.0432, 0.0431, 0.0429, 0.0429, 0.043, 0.0431,
        0.0433, 0.0435, 0.0436, 0.0434, 0.0441, 0.0439, 0.0437, 0.0439, 0.0435, 0.0433, 0.044,
        0.0442, 0.0437, 0.0433, 0.0433, 0.0436, 0.0431, 0.0432, 0.0432, 0.043, 0.0428, 0.0429,
        0.0433, 0.0436, 0.0436, 0.0441, 0.0439, 0.0436, 0.0433, 0.0432, 0.043, 0.0429, 0.0428,
        0.0428, 0.043, 0.0429, 0.0431, 0.043, 0.0429, 0.0427, 0.0426, 0.0426, 0.0426, 0.0431,
        0.0433, 0.0433,
    ];

    vars.sofr.clear_fixings().unwrap();
    vars.sofr
        .add_fixings(&past_dates, &past_rates, false)
        .unwrap();

    let fed_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::FederalReserve));

    let cases = vec![
        // coupon ends on a fixing holiday, vanilla case
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1344.444444444),
                (d(20, Month::October, 2024), 2688.88888888),
                (d(21, Month::October, 2024), 4033.333333333),
                (d(22, Month::October, 2024), 5372.76224074),
                (d(2, Month::March, 2025), 169984.93805796764),
                (d(3, Month::March, 2025), 171224.80883054345),
                (d(17, Month::April, 2025), 226499.35892772756),
                (d(18, Month::April, 2025), 227726.5388507987),
                (d(19, Month::April, 2025), 227726.5388507987),
                (d(20, Month::April, 2025), 227726.5388507987),
                (d(21, Month::April, 2025), 227726.5388507987),
                (d(22, Month::April, 2025), 227726.5388507987),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with obs-shift, but no lookback
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 0,
            obs_shift: true,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1344.444444444),
                (d(20, Month::October, 2024), 2688.88888888),
                (d(21, Month::October, 2024), 4033.333333333),
                (d(22, Month::October, 2024), 5372.76224074),
                (d(2, Month::March, 2025), 169984.93805796764),
                (d(3, Month::March, 2025), 171224.80883054345),
                (d(17, Month::April, 2025), 226499.35892772756),
                (d(18, Month::April, 2025), 227726.5388507987),
                (d(19, Month::April, 2025), 227726.5388507987),
                (d(20, Month::April, 2025), 227726.5388507987),
                (d(21, Month::April, 2025), 227726.5388507987),
                (d(22, Month::April, 2025), 227726.5388507987),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with 4d lockout
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 4,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1344.444444444),
                (d(20, Month::October, 2024), 2688.88888888),
                (d(21, Month::October, 2024), 4033.333333333),
                (d(22, Month::October, 2024), 5372.76224074),
                (d(2, Month::March, 2025), 169984.93805796764),
                (d(3, Month::March, 2025), 171224.80883054345),
                (d(17, Month::April, 2025), 226496.51858061668),
                (d(18, Month::April, 2025), 227726.53885632323),
                (d(19, Month::April, 2025), 227726.53885632323),
                (d(20, Month::April, 2025), 227726.53885632323),
                (d(21, Month::April, 2025), 227726.53885632323),
                (d(22, Month::April, 2025), 227726.53885632323),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with 4d lockout, with obs-shift but no lookback
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 0,
            obs_shift: true,
            lockout_days: 4,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1344.444444444),
                (d(20, Month::October, 2024), 2688.88888888),
                (d(21, Month::October, 2024), 4033.333333333),
                (d(22, Month::October, 2024), 5372.76224074),
                (d(2, Month::March, 2025), 169984.93805796764),
                (d(3, Month::March, 2025), 171224.80883054345),
                (d(17, Month::April, 2025), 226496.51858061668),
                (d(18, Month::April, 2025), 227726.53885632323),
                (d(19, Month::April, 2025), 227726.53885632323),
                (d(20, Month::April, 2025), 227726.53885632323),
                (d(21, Month::April, 2025), 227726.53885632323),
                (d(22, Month::April, 2025), 227726.53885632323),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with 5d lookback
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 5,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1338.888888888),
                (d(20, Month::October, 2024), 2677.777777777),
                (d(21, Month::October, 2024), 4016.666666666),
                (d(22, Month::October, 2024), 5353.314449075),
                (d(2, Month::March, 2025), 171188.0732570225),
                (d(3, Month::March, 2025), 172413.9709083072),
                (d(17, Month::April, 2025), 227743.262731344),
                (d(18, Month::April, 2025), 228984.79712184728),
                (d(19, Month::April, 2025), 228984.79712184728),
                (d(20, Month::April, 2025), 228984.79712184728),
                (d(21, Month::April, 2025), 228984.79712184728),
                (d(22, Month::April, 2025), 228984.79712184728),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with 5d lookback and obs-shift
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 5,
            obs_shift: true,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1338.888888888),
                (d(20, Month::October, 2024), 2677.777777777),
                (d(21, Month::October, 2024), 4016.666666666),
                (d(22, Month::October, 2024), 5347.239116048),
                (d(1, Month::March, 2025), 169713.19769125758),
                (d(2, Month::March, 2025), 170979.7140919386),
                (d(3, Month::March, 2025), 172246.23049261962),
                (d(17, Month::April, 2025), 227590.6084479198),
                (d(18, Month::April, 2025), 228832.36294407956),
                (d(19, Month::April, 2025), 228832.36294407956),
                (d(20, Month::April, 2025), 228832.36294407956),
                (d(21, Month::April, 2025), 228832.36294407956),
                (d(22, Month::April, 2025), 228832.36294407956),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with 5d lookback and 4d lockout
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 5,
            obs_shift: false,
            lockout_days: 4,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1338.8888888887784),
                (d(20, Month::October, 2024), 2677.7777777775568),
                (d(21, Month::October, 2024), 4016.666666666),
                (d(22, Month::October, 2024), 5353.314449074),
                (d(2, Month::March, 2025), 171188.07325702257),
                (d(3, Month::March, 2025), 172413.970908307),
                (d(17, Month::April, 2025), 227714.85583612081),
                (d(18, Month::April, 2025), 228950.70471453448),
                (d(19, Month::April, 2025), 228950.70471453448),
                (d(20, Month::April, 2025), 228950.70471453448),
                (d(21, Month::April, 2025), 228950.70471453448),
                (d(22, Month::April, 2025), 228950.70471453448),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon ends on a fixing holiday with 5d lookback, obs-shift, and 4d lockout
        TestCase {
            start_date: d(18, Month::October, 2024),
            end_date: d(18, Month::April, 2025),
            lookback_days: 5,
            obs_shift: true,
            lockout_days: 4,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::October, 2024), 0.0),
                (d(19, Month::October, 2024), 1338.8888888887784),
                (d(20, Month::October, 2024), 2677.7777777775568),
                (d(21, Month::October, 2024), 4016.666666666),
                (d(22, Month::October, 2024), 5347.2391160482857),
                (d(1, Month::March, 2025), 169713.19769125758),
                (d(2, Month::March, 2025), 170979.7140919386),
                (d(3, Month::March, 2025), 172246.23049261962),
                (d(17, Month::April, 2025), 227562.35458301706),
                (d(18, Month::April, 2025), 228798.4531716943),
                (d(19, Month::April, 2025), 228798.4531716943),
                (d(20, Month::April, 2025), 228798.4531716943),
                (d(21, Month::April, 2025), 228798.4531716943),
                (d(22, Month::April, 2025), 228798.4531716943),
                (d(23, Month::April, 2025), 0.0),
            ],
        },
        // coupon starts on a fixing holiday
        TestCase {
            start_date: d(18, Month::April, 2025),
            end_date: d(19, Month::May, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::April, 2025), 0.0),
                (d(19, Month::April, 2025), 1200.0),
                (d(20, Month::April, 2025), 2400.0),
                (d(21, Month::April, 2025), 3600.0),
                (d(22, Month::April, 2025), 4800.432),
                (d(15, Month::May, 2025), 32462.79161128074),
                (d(16, Month::May, 2025), 33663.900351055265),
                (d(17, Month::May, 2025), 34862.365761374473),
                (d(18, Month::May, 2025), 36060.831171695892),
                (d(19, Month::May, 2025), 37259.296582012881),
                (d(20, Month::May, 2025), 37259.296582012881),
                (d(21, Month::May, 2025), 37259.296582012881),
                (d(22, Month::May, 2025), 0.0),
            ],
        },
        // test daycounter different than index with lookback
        TestCase {
            start_date: d(18, Month::April, 2025),
            end_date: d(19, Month::May, 2025),
            lookback_days: 5,
            obs_shift: true,
            lockout_days: 0,
            day_counter: Some(DayCounter::new(Actual365Fixed::new())),
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::April, 2025), 0.0),
                (d(19, Month::April, 2025), 1197.2602739727813),
                (d(20, Month::April, 2025), 2394.5205479455626),
                (d(21, Month::April, 2025), 3591.780821918343),
                (d(22, Month::April, 2025), 4756.5963949772768),
                (d(15, Month::May, 2025), 32114.584259337709),
                (d(16, Month::May, 2025), 33294.244344813727),
                (d(17, Month::May, 2025), 34449.672542982727),
                (d(18, Month::May, 2025), 35637.592285844192),
                (d(19, Month::May, 2025), 36825.512028705671),
                (d(20, Month::May, 2025), 36825.512028705671),
                (d(21, Month::May, 2025), 36825.512028705671),
                (d(22, Month::May, 2025), 0.0),
            ],
        },
        // test daycounter different than index
        TestCase {
            start_date: d(18, Month::April, 2025),
            end_date: d(19, Month::May, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 0,
            day_counter: Some(DayCounter::new(Actual365Fixed::new())),
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(18, Month::April, 2025), 0.0),
                (d(19, Month::April, 2025), 1183.5616438346101),
                (d(20, Month::April, 2025), 2367.1232876714103),
                (d(21, Month::April, 2025), 3550.6849315060199),
                (d(22, Month::April, 2025), 4734.6726575326247),
                (d(15, Month::May, 2025), 32018.095835783744),
                (d(16, Month::May, 2025), 33202.751031177795),
                (d(17, Month::May, 2025), 34384.799107109066),
                (d(18, Month::May, 2025), 35566.847183042526),
                (d(19, Month::May, 2025), 36748.895258971606),
                (d(20, Month::May, 2025), 36748.895258971606),
                (d(21, Month::May, 2025), 36748.895258971606),
                (d(22, Month::May, 2025), 0.0),
            ],
        },
        // lookback lands on a fixing holiday without obs-shift
        TestCase {
            start_date: d(25, Month::April, 2025),
            end_date: d(27, Month::May, 2025),
            lookback_days: 5,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(25, Month::April, 2025), 0.0),
                (d(26, Month::April, 2025), 1200.0),
                (d(27, Month::April, 2025), 2400.0),
                (d(28, Month::April, 2025), 3600.0),
                (d(22, Month::May, 2025), 32462.79161128074),
                (d(23, Month::May, 2025), 33663.900351055265),
                (d(24, Month::May, 2025), 34862.365761374473),
                (d(25, Month::May, 2025), 36060.831171695892),
                (d(26, Month::May, 2025), 37259.296582012881),
                (d(27, Month::May, 2025), 38457.761992334308),
                (d(28, Month::May, 2025), 38457.761992334308),
                (d(29, Month::May, 2025), 38457.761992334308),
                (d(30, Month::May, 2025), 0.0),
            ],
        },
        // lookback lands on a fixing holiday with obs-shift
        TestCase {
            start_date: d(25, Month::April, 2025),
            end_date: d(27, Month::May, 2025),
            lookback_days: 5,
            obs_shift: true,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(25, Month::April, 2025), 0.0),
                (d(26, Month::April, 2025), 1200.0),
                (d(27, Month::April, 2025), 2400.0),
                (d(28, Month::April, 2025), 3600.0),
                (d(22, Month::May, 2025), 32463.887689144285),
                (d(23, Month::May, 2025), 33665.178902847132),
                (d(24, Month::May, 2025), 34857.396658668215),
                (d(25, Month::May, 2025), 36059.3758537947),
                (d(26, Month::May, 2025), 37261.355048921192),
                (d(27, Month::May, 2025), 38463.334244047684),
                (d(28, Month::May, 2025), 38463.334244047684),
                (d(29, Month::May, 2025), 38463.334244047684),
                (d(30, Month::May, 2025), 0.0),
            ],
        },
        // Coupon period spans fixing holiday
        TestCase {
            start_date: d(14, Month::April, 2025),
            end_date: d(14, Month::May, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(14, Month::April, 2025), 0.0),
                (d(15, Month::April, 2025), 1202.7777777778858),
                (d(16, Month::April, 2025), 2414.0345586420867),
                (d(17, Month::April, 2025), 3611.5457944463355),
                (d(18, Month::April, 2025), 4811.9791799416953),
                (d(19, Month::April, 2025), 6012.4125654370528),
                (d(10, Month::May, 2025), 31317.54145558663),
                (d(11, Month::May, 2025), 32510.011880697577),
                (d(12, Month::May, 2025), 33702.482305808524),
                (d(13, Month::May, 2025), 34895.378045369798),
                (d(14, Month::May, 2025), 36093.990548857757),
                (d(15, Month::May, 2025), 36093.990548857757),
                (d(16, Month::May, 2025), 36093.990548857757),
                (d(17, Month::May, 2025), 0.0),
            ],
        },
        // Partially fixed coupon
        TestCase {
            start_date: d(14, Month::April, 2025),
            end_date: d(16, Month::June, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: Some(d(11, Month::June, 2025)),
            telescopic_upper_cut: Some(d(14, Month::June, 2025)),
            accruals: vec![
                (d(14, Month::April, 2025), 0.0),
                (d(15, Month::April, 2025), 1202.7777777778858),
                (d(16, Month::April, 2025), 2414.0345586420867),
                (d(17, Month::April, 2025), 3611.5457944463355),
                (d(18, Month::April, 2025), 4811.9791799416953),
                (d(19, Month::April, 2025), 6012.4125654370528),
                (d(28, Month::May, 2025), 52812.944149152048),
                (d(29, Month::May, 2025), 54022.074150490429),
                (d(30, Month::May, 2025), 55231.349583297902),
                (d(31, Month::May, 2025), 56440.988690997779),
                (d(1, Month::June, 2025), 57650.627798697671),
                (d(2, Month::June, 2025), 58860.266906397563),
                (d(3, Month::June, 2025), 60070.197028672112),
                (d(4, Month::June, 2025), 61280.272687407327),
                (d(5, Month::June, 2025), 62490.493900104753),
                (d(6, Month::June, 2025), 63700.860684274834),
                (d(7, Month::June, 2025), 64911.518669761303),
                (d(8, Month::June, 2025), 66122.176655245552),
                (d(9, Month::June, 2025), 67332.83464073202),
                (d(10, Month::June, 2025), 68543.783885914861),
                (d(11, Month::June, 2025), 69754.878790140312),
                (d(12, Month::June, 2025), 70966.119370929882),
                (d(13, Month::June, 2025), 72177.505645807381),
                (d(14, Month::June, 2025), 73389.183367278398),
                (d(15, Month::June, 2025), 74600.861088749429),
                (d(16, Month::June, 2025), 75812.538810220431),
                (d(17, Month::June, 2025), 75812.538810220431),
                (d(18, Month::June, 2025), 75812.538810220431),
                (d(19, Month::June, 2025), 0.0),
            ],
        },
        // Partially fixed coupon with 1d lockout
        TestCase {
            start_date: d(14, Month::April, 2025),
            end_date: d(16, Month::June, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 1,
            day_counter: None,
            telescopic_lower_cut: Some(d(11, Month::June, 2025)),
            telescopic_upper_cut: Some(d(14, Month::June, 2025)),
            accruals: vec![
                (d(14, Month::April, 2025), 0.0),
                (d(15, Month::April, 2025), 1202.7777777778858),
                (d(16, Month::April, 2025), 2414.0345586420867),
                (d(17, Month::April, 2025), 3611.5457944463355),
                (d(18, Month::April, 2025), 4811.9791799416953),
                (d(19, Month::April, 2025), 6012.4125654370528),
                (d(28, Month::May, 2025), 52812.944149152048),
                (d(29, Month::May, 2025), 54022.074150490429),
                (d(30, Month::May, 2025), 55231.349583297902),
                (d(31, Month::May, 2025), 56440.988690997779),
                (d(1, Month::June, 2025), 57650.627798697671),
                (d(2, Month::June, 2025), 58860.266906397563),
                (d(3, Month::June, 2025), 60070.197028672112),
                (d(4, Month::June, 2025), 61280.272687407327),
                (d(5, Month::June, 2025), 62490.493900104753),
                (d(6, Month::June, 2025), 63700.860684274834),
                (d(7, Month::June, 2025), 64911.518669761303),
                (d(8, Month::June, 2025), 66122.176655245552),
                (d(9, Month::June, 2025), 67332.83464073202),
                (d(10, Month::June, 2025), 68543.783885914861),
                (d(11, Month::June, 2025), 69754.878790140312),
                (d(12, Month::June, 2025), 70966.119370929882),
                (d(13, Month::June, 2025), 72177.505645807381),
                (d(14, Month::June, 2025), 73389.037632296531),
                (d(15, Month::June, 2025), 74600.569618785696),
                (d(16, Month::June, 2025), 75812.101605274845),
                (d(17, Month::June, 2025), 75812.101605274845),
                (d(18, Month::June, 2025), 75812.101605274845),
                (d(19, Month::June, 2025), 0.0),
            ],
        },
        // Partially fixed coupon with 5d lockout
        TestCase {
            start_date: d(14, Month::April, 2025),
            end_date: d(16, Month::June, 2025),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 5,
            day_counter: None,
            telescopic_lower_cut: Some(d(11, Month::June, 2025)),
            telescopic_upper_cut: Some(d(19, Month::June, 2025)),
            accruals: vec![
                (d(14, Month::April, 2025), 0.0),
                (d(15, Month::April, 2025), 1202.7777777778858),
                (d(16, Month::April, 2025), 2414.0345586420867),
                (d(17, Month::April, 2025), 3611.5457944463355),
                (d(18, Month::April, 2025), 4811.9791799416953),
                (d(19, Month::April, 2025), 6012.4125654370528),
                (d(28, Month::May, 2025), 52812.944149152048),
                (d(29, Month::May, 2025), 54022.074150490429),
                (d(30, Month::May, 2025), 55231.349583297902),
                (d(31, Month::May, 2025), 56440.988690997779),
                (d(1, Month::June, 2025), 57650.627798697671),
                (d(2, Month::June, 2025), 58860.266906397563),
                (d(3, Month::June, 2025), 60070.197028672112),
                (d(4, Month::June, 2025), 61280.272687407327),
                (d(5, Month::June, 2025), 62490.493900104753),
                (d(6, Month::June, 2025), 63700.860684274834),
                (d(7, Month::June, 2025), 64911.518669761303),
                (d(8, Month::June, 2025), 66122.176655245552),
                (d(9, Month::June, 2025), 67332.83464073202),
                (d(10, Month::June, 2025), 68543.929550799468),
                (d(11, Month::June, 2025), 69755.170154954802),
                (d(12, Month::June, 2025), 70966.556470726253),
                (d(13, Month::June, 2025), 72178.088515641997),
                (d(14, Month::June, 2025), 73389.766307232479),
                (d(15, Month::June, 2025), 74601.44409882075),
                (d(16, Month::June, 2025), 75813.121890411217),
                (d(17, Month::June, 2025), 75813.121890411217),
                (d(18, Month::June, 2025), 75813.121890411217),
                (d(19, Month::June, 2025), 0.0),
            ],
        },
        // partially fixed 5d lookback
        TestCase {
            start_date: d(23, Month::April, 2025),
            end_date: d(23, Month::June, 2025),
            lookback_days: 5,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(23, Month::April, 2025), 0.0),
                (d(24, Month::April, 2025), 1211.111111110160),
                (d(25, Month::April, 2025), 2408.478330246930),
                (d(26, Month::April, 2025), 3608.767347644810),
                (d(27, Month::April, 2025), 4809.056365047140),
                (d(28, Month::April, 2025), 6009.345382445020),
                (d(28, Month::May, 2025), 42072.0404553032),
                (d(29, Month::May, 2025), 43263.1417778784),
                (d(30, Month::May, 2025), 44451.5945829904),
                (d(31, Month::May, 2025), 45640.1880216828),
                (d(8, Month::June, 2025), 55246.0306584401),
                (d(9, Month::June, 2025), 56455.3805639378),
                (d(10, Month::June, 2025), 57665.0214144325),
                (d(11, Month::June, 2025), 58874.8077665890),
                (d(12, Month::June, 2025), 60084.7396379112),
                (d(13, Month::June, 2025), 61294.8170459027),
                (d(14, Month::June, 2025), 62505.1855855885),
                (d(15, Month::June, 2025), 63715.5541252765),
                (d(16, Month::June, 2025), 64925.9226649645),
                (d(17, Month::June, 2025), 66136.5823947113),
                (d(18, Month::June, 2025), 67347.3877486774),
                (d(19, Month::June, 2025), 68558.3387443800),
                (d(20, Month::June, 2025), 69769.2897400826),
                (d(21, Month::June, 2025), 70980.5320542944),
                (d(22, Month::June, 2025), 72191.7743685063),
                (d(23, Month::June, 2025), 73403.0166827182),
                (d(24, Month::June, 2025), 73403.0166827182),
                (d(25, Month::June, 2025), 73403.0166827182),
                (d(26, Month::June, 2025), 0.0),
            ],
        },
        // partially fixed 5d lookback with obsshift
        TestCase {
            start_date: d(23, Month::April, 2025),
            end_date: d(23, Month::June, 2025),
            lookback_days: 5,
            obs_shift: true,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: Some(d(10, Month::June, 2025)),
            telescopic_upper_cut: Some(d(21, Month::June, 2025)),
            accruals: vec![
                (d(23, Month::April, 2025), 0.0),
                (d(24, Month::April, 2025), 1211.111111110160),
                (d(25, Month::April, 2025), 2408.478330246930),
                (d(26, Month::April, 2025), 3604.817199922560),
                (d(27, Month::April, 2025), 4806.422933230080),
                (d(28, Month::April, 2025), 6008.0286665376),
                (d(29, Month::April, 2025), 7208.999619405480),
                (d(28, Month::May, 2025), 42077.6147132629),
                (d(29, Month::May, 2025), 43268.7166970069),
                (d(30, Month::May, 2025), 44457.1701618179),
                (d(31, Month::May, 2025), 45645.7642602892),
                (d(8, Month::June, 2025), 55248.4485876401),
                (d(9, Month::June, 2025), 56449.5018178061),
                (d(10, Month::June, 2025), 57659.1082384094),
                (d(11, Month::June, 2025), 58868.8643952469),
                (d(12, Month::June, 2025), 60078.7700574061),
                (d(13, Month::June, 2025), 61288.8250130815),
                (d(14, Month::June, 2025), 62515.4436336153),
                (d(15, Month::June, 2025), 63717.6637034925),
                (d(16, Month::June, 2025), 64919.8837733697),
                (d(17, Month::June, 2025), 66130.5341082391),
                (d(18, Month::June, 2025), 67341.3329076791),
                (d(19, Month::June, 2025), 68552.2800428873),
                (d(20, Month::June, 2025), 69754.9516225870),
                (d(21, Month::June, 2025), 70966.1922121385),
                (d(22, Month::June, 2025), 72169.0090292934),
                (d(23, Month::June, 2025), 73371.8258464483),
                (d(24, Month::June, 2025), 73371.8258464483),
                (d(25, Month::June, 2025), 73371.8258464483),
                (d(26, Month::June, 2025), 0.0),
            ],
        },
        // partially fixed 5d lookback with 4d lockout (C++ passes 5 for lockoutDays)
        TestCase {
            start_date: d(23, Month::April, 2025),
            end_date: d(23, Month::June, 2025),
            lookback_days: 5,
            obs_shift: false,
            lockout_days: 5,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(23, Month::April, 2025), 0.0),
                (d(24, Month::April, 2025), 1211.111111110160),
                (d(25, Month::April, 2025), 2408.478330246930),
                (d(26, Month::April, 2025), 3608.767347644810),
                (d(27, Month::April, 2025), 4809.056365047140),
                (d(28, Month::April, 2025), 6009.345382445020),
                (d(28, Month::May, 2025), 42072.0404553032),
                (d(29, Month::May, 2025), 43263.1417778784),
                (d(30, Month::May, 2025), 44451.5945829904),
                (d(31, Month::May, 2025), 45640.1880216828),
                (d(8, Month::June, 2025), 55246.0306584401),
                (d(9, Month::June, 2025), 56455.3805639378),
                (d(10, Month::June, 2025), 57665.0214144325),
                (d(11, Month::June, 2025), 58874.8077665890),
                (d(12, Month::June, 2025), 60084.7396379112),
                (d(13, Month::June, 2025), 61294.8170459027),
                (d(14, Month::June, 2025), 62505.0400080696),
                (d(15, Month::June, 2025), 63715.2629702364),
                (d(16, Month::June, 2025), 64925.4859324033),
                (d(17, Month::June, 2025), 66136.1456096188),
                (d(18, Month::June, 2025), 67346.9509110469),
                (d(19, Month::June, 2025), 68557.9018542048),
                (d(20, Month::June, 2025), 69768.8527973628),
                (d(21, Month::June, 2025), 70980.0950590167),
                (d(22, Month::June, 2025), 72191.3373206706),
                (d(23, Month::June, 2025), 73402.5795823268),
                (d(24, Month::June, 2025), 73402.5795823268),
                (d(25, Month::June, 2025), 73402.5795823268),
                (d(26, Month::June, 2025), 0.0),
            ],
        },
        // partially fixed 5d lookback with obsshift and 4d lockout
        TestCase {
            start_date: d(23, Month::April, 2025),
            end_date: d(23, Month::June, 2025),
            lookback_days: 5,
            obs_shift: true,
            lockout_days: 4,
            day_counter: None,
            telescopic_lower_cut: Some(d(10, Month::June, 2025)),
            telescopic_upper_cut: Some(d(26, Month::June, 2025)),
            accruals: vec![
                (d(23, Month::April, 2025), 0.0),
                (d(24, Month::April, 2025), 1211.111111110160),
                (d(25, Month::April, 2025), 2408.478330246930),
                (d(26, Month::April, 2025), 3604.817199922560),
                (d(27, Month::April, 2025), 4806.422933230080),
                (d(28, Month::April, 2025), 6008.0286665376),
                (d(29, Month::April, 2025), 7208.999619405480),
                (d(28, Month::May, 2025), 42077.6147132629),
                (d(29, Month::May, 2025), 43268.7166970069),
                (d(30, Month::May, 2025), 44457.1701618179),
                (d(31, Month::May, 2025), 45645.7642602892),
                (d(8, Month::June, 2025), 55248.4485876401),
                (d(9, Month::June, 2025), 56449.5018178061),
                (d(10, Month::June, 2025), 57659.1082384094),
                (d(11, Month::June, 2025), 58868.8643952469),
                (d(12, Month::June, 2025), 60078.7700574061),
                (d(13, Month::June, 2025), 61288.8250130815),
                (d(14, Month::June, 2025), 62515.4436336153),
                (d(15, Month::June, 2025), 63717.6637034925),
                (d(16, Month::June, 2025), 64919.8837733697),
                (d(17, Month::June, 2025), 66130.6771547586),
                (d(18, Month::June, 2025), 67341.6191264041),
                (d(19, Month::June, 2025), 68552.7095548175),
                (d(20, Month::June, 2025), 69755.3886698143),
                (d(21, Month::June, 2025), 70966.7750118714),
                (d(22, Month::June, 2025), 72169.6017069879),
                (d(23, Month::June, 2025), 73372.4284021044),
                (d(24, Month::June, 2025), 73372.4284021044),
                (d(25, Month::June, 2025), 73372.4284021044),
                (d(26, Month::June, 2025), 0.0),
            ],
        },
        // floating starts on holiday
        TestCase {
            start_date: d(26, Month::March, 2027),
            end_date: d(28, Month::June, 2027),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 0,
            day_counter: None,
            telescopic_lower_cut: None,
            telescopic_upper_cut: None,
            accruals: vec![
                (d(26, Month::March, 2027), 0.0),
                (d(27, Month::March, 2027), 1203.0671590612662),
                (d(28, Month::March, 2027), 2.0 * 1203.0671590612662),
                (d(29, Month::March, 2027), 3.0 * 1203.0671590612662),
                (d(30, Month::March, 2027), 4812.4857244213899),
                (d(31, Month::March, 2027), 6015.914708716874),
                (d(25, Month::June, 2027), 110054.18406154988),
                (d(26, Month::June, 2027), 111270.41832775576),
                (d(27, Month::June, 2027), 112486.65259396384),
                (d(28, Month::June, 2027), 113702.88686016972),
                (d(29, Month::June, 2027), 113702.88686016972),
                (d(30, Month::June, 2027), 113702.88686016972),
                (d(1, Month::July, 2027), 0.0),
            ],
        },
        // floating ends on holiday
        TestCase {
            start_date: d(26, Month::February, 2027),
            end_date: d(26, Month::March, 2027),
            lookback_days: 0,
            obs_shift: false,
            lockout_days: 1,
            day_counter: None,
            telescopic_lower_cut: Some(d(25, Month::March, 2027)),
            telescopic_upper_cut: Some(d(26, Month::March, 2027)),
            accruals: vec![
                (d(25, Month::March, 2027), 32527.788409235647),
                (d(26, Month::March, 2027), 33734.551129034335),
                (d(31, Month::March, 2027), 0.0),
            ],
        },
    ];

    let make_coupon = |tc: &TestCase, telescopic_value_dates: bool| {
        let dc = tc
            .day_counter
            .clone()
            .unwrap_or_else(|| vars.sofr.day_counter().clone());
        let pay_date = fed_cal
            .advance(
                tc.end_date,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        vars.try_make_coupon(
            tc.start_date,
            tc.end_date,
            Some(tc.lookback_days),
            tc.lockout_days,
            tc.obs_shift,
            telescopic_value_dates,
            RateAveragingType::Compound,
            Some(pay_date),
            10_000_000.0,
            Some(dc),
            None,
            None,
            None,
        )
        .unwrap()
    };

    let check_accruals = |cpn: &OvernightIndexedCoupon,
                          accruals: &[(Date, Real)],
                          telescopic_lower_cut: Option<Date>,
                          telescopic_upper_cut: Option<Date>| {
        for &(accrual_date, accrual_amnt) in accruals {
            let outside_cut = match (telescopic_lower_cut, telescopic_upper_cut) {
                (Some(lo), Some(hi)) => accrual_date < lo || accrual_date >= hi,
                _ => true,
            };
            if outside_cut {
                check_ois_coupon_result(
                    "accrual amount",
                    cpn.accrued_amount(accrual_date, vars.today).unwrap(),
                    accrual_amnt,
                    1e-8,
                );
            }
        }
    };

    for tc in &cases {
        let cpn = make_coupon(tc, false);
        check_accruals(&cpn, &tc.accruals, None, None);
        if cpn.can_apply_telescopic_formula() {
            let cpn_telescopic = make_coupon(tc, true);
            check_accruals(
                &cpn_telescopic,
                &tc.accruals,
                tc.telescopic_lower_cut,
                tc.telescopic_upper_cut,
            );
        }
    }
}

#[test]
fn test_error_when_curve_null_or_too_narrow() {
    let mut vars = CommonVars::with_eval_date(d(26, Month::March, 2026));
    let coupon = vars
        .try_make_coupon(
            d(31, Month::March, 2026),
            d(31, Month::March, 2027),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(2, Month::April, 2027)),
            1.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    let err = coupon.rate(vars.today).unwrap_err();
    assert!(
        err.to_string()
            .contains("null term structure set to this instance"),
        "unexpected error: {err}"
    );

    let today = vars.today;
    let get_curve = |end_date: Date, extrapolate: bool| -> Arc<dyn YieldTermStructure> {
        let mut curve = DiscountCurve::new(
            vec![today, end_date],
            vec![1.0, 0.9],
            DayCounter::new(Actual360::new()),
        )
        .unwrap();
        if extrapolate {
            curve.enable_extrapolation();
        }
        Arc::new(curve)
    };

    let accrual_end = coupon.accrual_end_date();
    vars.link_forecast_curve(get_curve(accrual_end - 1, false));
    let cpn_narrow = vars
        .try_make_coupon(
            d(31, Month::March, 2026),
            d(31, Month::March, 2027),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(2, Month::April, 2027)),
            1.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    let err = cpn_narrow.rate(vars.today).unwrap_err();
    assert!(
        err.to_string().contains("coupon requires a range"),
        "unexpected error: {err}"
    );

    vars.link_forecast_curve(get_curve(accrual_end, false));
    let cpn_exact = vars
        .try_make_coupon(
            d(31, Month::March, 2026),
            d(31, Month::March, 2027),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(2, Month::April, 2027)),
            1.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert!(cpn_exact.rate(vars.today).is_ok());

    vars.link_forecast_curve(get_curve(accrual_end - 1, true));
    let cpn_extrap = vars
        .try_make_coupon(
            d(31, Month::March, 2026),
            d(31, Month::March, 2027),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(2, Month::April, 2027)),
            1.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert!(cpn_extrap.rate(vars.today).is_ok());
}

#[test]
fn test_ex_coupon_accrued_amount_around_accrual_end_date() {
    let mut vars = CommonVars::with_eval_date(d(26, Month::March, 2026));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.04,
        DayCounter::new(Actual360::new()),
    ));
    let ex_cpn_date = d(27, Month::March, 2027);
    let coupon = vars
        .try_make_coupon(
            d(31, Month::March, 2026),
            d(31, Month::March, 2027),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(2, Month::April, 2027)),
            100.0,
            None,
            None,
            None,
            Some(ex_cpn_date),
        )
        .unwrap();
    assert!(coupon.trading_ex_coupon(ex_cpn_date));
    check_ois_coupon_result(
        "exCoupon accrued amount",
        coupon
            .accrued_amount(d(27, Month::March, 2027), vars.today)
            .unwrap(),
        -0.0445,
        1e-5,
    );
    check_ois_coupon_result(
        "exCoupon accrued amount",
        coupon
            .accrued_amount(d(30, Month::March, 2027), vars.today)
            .unwrap(),
        -0.01134,
        1e-5,
    );
    check_ois_coupon_result(
        "exCoupon accrued amount",
        coupon
            .accrued_amount(d(31, Month::March, 2027), vars.today)
            .unwrap(),
        0.0,
        1e-12,
    );
    check_ois_coupon_result(
        "exCoupon accrued amount",
        coupon
            .accrued_amount(d(1, Month::April, 2027), vars.today)
            .unwrap(),
        0.0,
        1e-12,
    );
}

#[test]
fn test_accrued_amount_ex_coupon_date_after_accrual_end_date() {
    let mut vars = CommonVars::with_eval_date(d(26, Month::March, 2026));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.04,
        DayCounter::new(Actual360::new()),
    ));
    let ex_cpn_date = d(1, Month::April, 2027);
    let coupon = vars
        .try_make_coupon(
            d(31, Month::March, 2026),
            d(31, Month::March, 2027),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(2, Month::April, 2027)),
            100.0,
            None,
            None,
            None,
            Some(ex_cpn_date),
        )
        .unwrap();
    assert!(coupon.trading_ex_coupon(ex_cpn_date));
    check_ois_coupon_result(
        "exCoupon accrued amount",
        coupon.accrued_amount(ex_cpn_date, vars.today).unwrap(),
        0.0,
        1e-12,
    );
}

#[test]
fn test_accrued_amount_in_advance() {
    let mut vars = CommonVars::with_eval_date(d(21, Month::April, 2026));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.04,
        DayCounter::new(Actual360::new()),
    ));

    let coupon_advance = vars
        .try_make_coupon(
            d(23, Month::April, 2027),
            d(23, Month::April, 2028),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(25, Month::April, 2028)),
            10_000_000.0,
            None,
            Some(d(23, Month::April, 2026)),
            Some(d(23, Month::April, 2027)),
            None,
        )
        .unwrap();
    let coupon_arrears = vars
        .try_make_coupon(
            coupon_advance.rate_computation_start_date().unwrap(),
            coupon_advance.rate_computation_end_date().unwrap(),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            None,
            10_000_000.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

    assert_eq!(
        coupon_advance.interest_dates(),
        coupon_arrears.interest_dates()
    );
    assert_eq!(coupon_advance.value_dates(), coupon_arrears.value_dates());
    check_ois_coupon_result(
        "in advance swapletRate",
        coupon_advance.rate(vars.today).unwrap(),
        coupon_arrears.rate(vars.today).unwrap(),
        1e-12,
    );

    let one_day_interest =
        coupon_advance.rate(vars.today).unwrap() / 360.0 * coupon_advance.nominal();
    check_ois_coupon_result(
        "in advance accruedAmount",
        coupon_advance
            .accrued_amount(vars.today, vars.today)
            .unwrap(),
        0.0,
        1e-12,
    );
    for i in 0..4 {
        check_ois_coupon_result(
            &format!("in advance accruedAmount {i} days after accrualStartDate"),
            coupon_advance
                .accrued_amount(coupon_advance.accrual_start_date() + i, vars.today)
                .unwrap(),
            Real::from(i) * one_day_interest,
            1e-12,
        );
    }
    let total_amount = coupon_advance.amount(vars.today).unwrap();
    check_ois_coupon_result(
        "in advance accruedAmount 1 day prior to accrualEndDate",
        coupon_advance
            .accrued_amount(coupon_advance.accrual_end_date() - 1, vars.today)
            .unwrap(),
        total_amount - one_day_interest,
        1e-12,
    );
    for i in 0..3 {
        check_ois_coupon_result(
            &format!("in advance accruedAmount {i} days after accrualEndDate"),
            total_amount,
            coupon_advance
                .accrued_amount(coupon_advance.accrual_end_date() + i, vars.today)
                .unwrap(),
            1e-12,
        );
    }
    check_ois_coupon_result(
        "in advance accruedAmount day after paymentDate",
        coupon_advance
            .accrued_amount(coupon_advance.date() + 1, vars.today)
            .unwrap(),
        0.0,
        1e-12,
    );
}

#[test]
fn test_rate_computation_start_date_fixing_holiday() {
    let mut vars = CommonVars::with_eval_date(d(16, Month::April, 2025));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.04,
        DayCounter::new(Actual360::new()),
    ));

    let coupon = vars
        .try_make_coupon(
            d(21, Month::April, 2025),
            d(21, Month::April, 2026),
            Some(0),
            0,
            false,
            true,
            RateAveragingType::Compound,
            Some(d(23, Month::April, 2026)),
            10_000_000.0,
            None,
            Some(d(18, Month::April, 2025)),
            Some(d(20, Month::April, 2026)),
            None,
        )
        .unwrap();

    assert!(
        vars.sofr
            .fixing_calendar()
            .is_holiday(coupon.rate_computation_start_date().unwrap())
    );
    check_ois_coupon_result(
        "accruedAmount",
        coupon.accrued_amount(vars.today, vars.today).unwrap(),
        0.0,
        1e-12,
    );
    check_ois_coupon_result(
        "accruedAmount",
        coupon
            .accrued_amount(coupon.accrual_start_date(), vars.today)
            .unwrap(),
        0.0,
        1e-12,
    );
    let accrued = ((1.0
        + vars
            .sofr
            .fixing(d(17, Month::April, 2025), vars.today, false)
            .unwrap()
            * 3.0
            / 360.0)
        * (1.0
            + vars
                .sofr
                .fixing(d(21, Month::April, 2025), vars.today, false)
                .unwrap()
                / 360.0)
        - 1.0)
        / 4.0
        * coupon.nominal();
    check_ois_coupon_result(
        "accruedAmount",
        coupon
            .accrued_amount(coupon.accrual_start_date() + 1, vars.today)
            .unwrap(),
        accrued,
        1e-8,
    );
}

#[test]
fn test_overnight_leg_weekend_stub() {
    let mut vars = CommonVars::with_eval_date(d(16, Month::April, 2025));
    vars.link_forecast_curve(flat_rate(
        vars.today,
        0.04,
        DayCounter::new(Actual360::new()),
    ));

    let schedule = Schedule::from_dates(
        vec![
            d(27, Month::March, 2026), // Friday
            d(28, Month::March, 2026), // Saturday
            d(30, Month::March, 2026), // Monday
        ],
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        None,
        None,
        None,
        None,
        Vec::new(),
    )
    .unwrap();

    let notional = 10_000_000.0;
    let leg = OvernightLeg::new(schedule, Arc::clone(&vars.sofr))
        .with_notional(notional)
        .build(None)
        .unwrap();

    assert_eq!(leg.len(), 2);

    let one_day_interest = vars
        .sofr
        .fixing(d(27, Month::March, 2026), vars.today, false)
        .unwrap()
        / 360.0
        * notional;
    let test_cases = [
        (d(27, Month::March, 2026), 0.0),
        (d(28, Month::March, 2026), one_day_interest),
        (d(29, Month::March, 2026), one_day_interest),
        (d(30, Month::March, 2026), 2.0 * one_day_interest),
        (d(31, Month::March, 2026), 0.0),
    ];

    for &(value_date, accrued_amount) in &test_cases {
        check_ois_coupon_result(
            "leg accruedAmount",
            CashFlows::accrued_amount(&leg, true, value_date, vars.today).unwrap(),
            accrued_amount,
            1e-8,
        );
    }
}
