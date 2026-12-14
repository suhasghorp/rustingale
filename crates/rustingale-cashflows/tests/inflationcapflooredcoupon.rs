//! Integration tests ported from QuantLib C++ `test-suite/inflationcapflooredcoupon.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{
    BachelierYoYInflationCouponPricer, BlackYoYInflationCouponPricer, CashFlow, CashFlows, Coupon,
    FixedRateLeg, InflationCoupon, InflationCouponPricer, Leg,
    UnitDisplacedBlackYoYInflationCouponPricer, YoYInflationCoupon, YoYInflationLeg,
    set_inflation_coupon_pricer,
};
use rustingale_core::{
    Compounding, Integer, Natural, OptionType, QL_MAX_REAL, QL_MIN_REAL, Rate, Real, Spread,
    Volatility,
};
use rustingale_indexes::{
    CpiInterpolationType, Index, InflationIndex, UKRPI, YoYInflationIndex, ZeroInflationIndex,
};
use rustingale_math::Brent;
use rustingale_termstructures::{
    ConstantYoYOptionletVolatility, FlatForward, InterpolatedYoYInflationCurve, VolatilityType,
    YieldTermStructure, YoYInflationTermStructure, YoYOptionletVolatilitySurface,
    bachelier_black_formula, black_formula, inflation_period,
};
use rustingale_time::calendars::united_kingdom::{UnitedKingdom, UnitedKingdomMarket};
use rustingale_time::daycounters::{
    ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum YoYCapFloorType {
    Cap,
    Floor,
    Collar,
}

#[expect(clippy::too_many_arguments, reason = "local bootstrap helper")]
fn bootstrap_yoy_curve(
    eval_date: Date,
    base_date: Date,
    yy_data: &[(Date, Rate)],
    rpi: &Arc<ZeroInflationIndex>,
    observation_lag: Period,
    calendar: &Calendar,
    bdc: BusinessDayConvention,
    dc: &DayCounter,
    nominal_ts: &Arc<dyn YieldTermStructure>,
) -> Arc<dyn YoYInflationTermStructure> {
    let base_yy_rate = yy_data[0].1 / 100.0;
    let mut dates = vec![base_date];
    let mut rates = vec![base_yy_rate];

    for &(maturity, quote_pct) in yy_data {
        let quote = quote_pct / 100.0;
        let lagged_maturity = maturity.checked_sub_period(observation_lag).unwrap();
        let pillar_date = inflation_period(lagged_maturity, rpi.frequency())
            .unwrap()
            .0;

        let schedule = MakeSchedule::new()
            .from(eval_date)
            .to(maturity)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_convention(BusinessDayConvention::Unadjusted)
            .with_calendar(calendar.clone())
            .backwards()
            .build()
            .unwrap();

        let fixed_leg = FixedRateLeg::new(schedule.clone())
            .with_notional(1.0)
            .with_coupon_rate(quote, dc.clone(), Compounding::Simple, Frequency::Annual)
            .unwrap()
            .with_payment_adjustment(bdc)
            .build()
            .unwrap();
        let fixed_npv =
            CashFlows::npv(&fixed_leg, &**nominal_ts, false, None, None, eval_date).unwrap();

        dates.push(pillar_date);
        rates.push(quote);

        let k = rates.len() - 1;
        let solved = Brent::default()
            .with_lower_bound(-0.999)
            .solve_with_step(
                |r| {
                    let mut cand_rates = rates.clone();
                    cand_rates[k] = r;
                    let curve: Arc<dyn YoYInflationTermStructure> = Arc::new(
                        InterpolatedYoYInflationCurve::new(
                            eval_date,
                            dates.clone(),
                            cand_rates,
                            rpi.frequency(),
                            dc.clone(),
                            None,
                        )
                        .unwrap(),
                    );
                    let idx = Arc::new(YoYInflationIndex::from_underlying(
                        Arc::clone(rpi),
                        Some(curve),
                    ));
                    let yoy_leg = YoYInflationLeg::new(
                        schedule.clone(),
                        calendar.clone(),
                        idx,
                        observation_lag,
                        CpiInterpolationType::Flat,
                    )
                    .with_notional(1.0)
                    .with_payment_day_counter(dc.clone())
                    .with_payment_adjustment(bdc)
                    .build()
                    .unwrap();
                    let yoy_npv =
                        CashFlows::npv(&yoy_leg, &**nominal_ts, false, None, None, eval_date)
                            .unwrap();
                    yoy_npv - fixed_npv
                },
                1e-12,
                quote,
                0.001,
            )
            .unwrap();
        rates[k] = solved;
    }

    Arc::new(
        InterpolatedYoYInflationCurve::new(
            eval_date,
            dates,
            rates,
            rpi.frequency(),
            dc.clone(),
            None,
        )
        .unwrap(),
    )
}

struct CommonVars {
    length: Integer,
    volatility: Volatility,
    frequency: Frequency,
    nominals: Vec<Real>,
    calendar: Calendar,
    convention: BusinessDayConvention,
    evaluation_date: Date,
    settlement_days: Natural,
    start_date: Date,
    observation_lag: Period,
    dc: DayCounter,
    iir: Arc<YoYInflationIndex>,
    nominal_ts: Arc<dyn YieldTermStructure>,
    yoy_ts: Arc<dyn YoYInflationTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let frequency = Frequency::Annual;
        let volatility = 0.01;
        let length = 7;
        let calendar = Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement));
        let convention = BusinessDayConvention::ModifiedFollowing;
        let today = Date::new(13, Month::August, 2007).unwrap();
        let evaluation_date = calendar.adjust(today, BusinessDayConvention::Following);
        let settlement_days: Natural = 0;
        let settlement = calendar
            .advance(
                today,
                settlement_days as i32,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let start_date = settlement;
        let dc = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));

        let from = Date::new(1, Month::January, 2005).unwrap();
        let to = Date::new(13, Month::August, 2007).unwrap();
        let rpi_schedule = MakeSchedule::new()
            .from(from)
            .to(to)
            .with_tenor(Period::new(1, TimeUnit::Months))
            .with_calendar(calendar.clone())
            .with_convention(BusinessDayConvention::ModifiedFollowing)
            .build()
            .unwrap();
        let fix_data = [
            189.9, 189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1, 193.3, 193.6,
            194.1, 193.4, 194.2, 195.0, 196.5, 197.7, 198.5, 198.5, 199.2, 200.1, 200.4, 201.1,
            202.7, 201.6, 203.1, 204.4, 205.4, 206.2, 207.3, -999.0, -999.0,
        ];
        assert_eq!(rpi_schedule.len(), fix_data.len());

        let rpi = Arc::new(UKRPI::new(None).into_zero_inflation());
        for (i, &val) in fix_data.iter().enumerate() {
            rpi.add_fixing(rpi_schedule.date(i).unwrap(), val, false)
                .unwrap();
        }

        let nominal_ts: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::new(
                evaluation_date,
                0.05,
                DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
                Compounding::Continuous,
                Frequency::NoFrequency,
            )
            .unwrap(),
        );

        let observation_lag = Period::new(2, TimeUnit::Months);
        let yy_data = [
            (Date::new(13, Month::August, 2008).unwrap(), 2.95),
            (Date::new(13, Month::August, 2009).unwrap(), 2.95),
            (Date::new(13, Month::August, 2010).unwrap(), 2.93),
            (Date::new(15, Month::August, 2011).unwrap(), 2.955),
            (Date::new(13, Month::August, 2012).unwrap(), 2.945),
            (Date::new(13, Month::August, 2013).unwrap(), 2.985),
            (Date::new(13, Month::August, 2014).unwrap(), 3.01),
            (Date::new(13, Month::August, 2015).unwrap(), 3.035),
            (Date::new(13, Month::August, 2016).unwrap(), 3.055),
            (Date::new(13, Month::August, 2017).unwrap(), 3.075),
            (Date::new(13, Month::August, 2019).unwrap(), 3.105),
            (Date::new(15, Month::August, 2022).unwrap(), 3.135),
            (Date::new(13, Month::August, 2027).unwrap(), 3.155),
            (Date::new(13, Month::August, 2032).unwrap(), 3.145),
            (Date::new(13, Month::August, 2037).unwrap(), 3.145),
        ];

        let base_date = rpi.last_fixing_date().unwrap();
        let yoy_ts = bootstrap_yoy_curve(
            evaluation_date,
            base_date,
            &yy_data,
            &rpi,
            observation_lag,
            &calendar,
            convention,
            &dc,
            &nominal_ts,
        );
        let iir = Arc::new(YoYInflationIndex::from_underlying(
            rpi,
            Some(Arc::clone(&yoy_ts)),
        ));

        Self {
            length,
            volatility,
            frequency,
            nominals: vec![1_000_000.0],
            calendar,
            convention,
            evaluation_date,
            settlement_days,
            start_date,
            observation_lag,
            dc,
            iir,
            nominal_ts,
            yoy_ts,
        }
    }

    fn make_yoy_leg(
        &self,
        start_date: Date,
        length: Integer,
        gearing: Rate,
        spread: Spread,
    ) -> Leg {
        let end_date = self
            .calendar
            .advance(
                start_date,
                length,
                TimeUnit::Years,
                BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        let schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(self.frequency).unwrap(),
            self.calendar.clone(),
            BusinessDayConvention::Unadjusted,
            BusinessDayConvention::Unadjusted,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap();

        let n = length as usize;
        YoYInflationLeg::new(
            schedule,
            self.calendar.clone(),
            Arc::clone(&self.iir),
            self.observation_lag,
            CpiInterpolationType::Flat,
        )
        .with_notionals(self.nominals.clone())
        .with_payment_day_counter(self.dc.clone())
        .with_gearings(vec![gearing; n])
        .with_spreads(vec![spread; n])
        .with_payment_adjustment(self.convention)
        .build()
        .unwrap()
    }

    fn make_fixed_leg(&self, start_date: Date, length: Integer) -> Leg {
        let end_date = self
            .calendar
            .advance(start_date, length, TimeUnit::Years, self.convention, false)
            .unwrap();
        let schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(self.frequency).unwrap(),
            self.calendar.clone(),
            self.convention,
            self.convention,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap();
        let coupons = vec![0.0; length as usize];
        FixedRateLeg::new(schedule)
            .with_notionals(self.nominals.clone())
            .with_coupon_rates(
                &coupons,
                self.dc.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )
            .unwrap()
            .build()
            .unwrap()
    }

    fn make_vol_surface(
        &self,
        volatility: Volatility,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Arc<dyn YoYOptionletVolatilitySurface> {
        Arc::new(
            ConstantYoYOptionletVolatility::from_settlement_days(
                volatility,
                self.evaluation_date,
                self.settlement_days,
                self.calendar.clone(),
                self.convention,
                self.dc.clone(),
                self.observation_lag,
                self.frequency,
                false,
                QL_MIN_REAL,
                QL_MAX_REAL,
                vol_type,
                displacement,
            )
            .unwrap(),
        )
    }

    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib test helper")]
    fn make_yoy_cap_floored_leg(
        &self,
        which: usize,
        start_date: Date,
        length: Integer,
        caps: &[Rate],
        floors: &[Rate],
        volatility: Volatility,
        gearing: Rate,
        spread: Spread,
    ) -> Leg {
        let (vol_type, displacement) = match which {
            0 => (VolatilityType::ShiftedLognormal, 0.0),
            1 => (VolatilityType::ShiftedLognormal, 1.0),
            2 => (VolatilityType::Normal, 0.0),
            _ => panic!("unknown coupon pricer request: which = {which}"),
        };
        let vol = self.make_vol_surface(volatility, vol_type, displacement);

        let pricer: Arc<dyn InflationCouponPricer> = match which {
            0 => Arc::new(BlackYoYInflationCouponPricer::new(
                Some(vol),
                Some(Arc::clone(&self.nominal_ts)),
            )),
            1 => Arc::new(UnitDisplacedBlackYoYInflationCouponPricer::new(
                Some(vol),
                Some(Arc::clone(&self.nominal_ts)),
            )),
            2 => Arc::new(BachelierYoYInflationCouponPricer::new(
                Some(vol),
                Some(Arc::clone(&self.nominal_ts)),
            )),
            _ => unreachable!(),
        };

        let end_date = self
            .calendar
            .advance(
                start_date,
                length,
                TimeUnit::Years,
                BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        let schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(self.frequency).unwrap(),
            self.calendar.clone(),
            BusinessDayConvention::Unadjusted,
            BusinessDayConvention::Unadjusted,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap();

        let n = length as usize;
        let caps_opt: Vec<Option<Rate>> = caps.iter().copied().map(Some).collect();
        let floors_opt: Vec<Option<Rate>> = floors.iter().copied().map(Some).collect();

        let yoy_leg = YoYInflationLeg::new(
            schedule,
            self.calendar.clone(),
            Arc::clone(&self.iir),
            self.observation_lag,
            CpiInterpolationType::Flat,
        )
        .with_notionals(self.nominals.clone())
        .with_payment_day_counter(self.dc.clone())
        .with_payment_adjustment(self.convention)
        .with_gearings(vec![gearing; n])
        .with_spreads(vec![spread; n])
        .with_caps(caps_opt)
        .with_floors(floors_opt)
        .build()
        .unwrap();

        set_inflation_coupon_pricer(&yoy_leg, pricer).unwrap();
        yoy_leg
    }

    fn swap_npv(&self, first_leg: &Leg, second_leg: &Leg) -> Real {
        let npv0 = CashFlows::npv(
            first_leg,
            &*self.nominal_ts,
            false,
            None,
            None,
            self.evaluation_date,
        )
        .unwrap();
        let npv1 = CashFlows::npv(
            second_leg,
            &*self.nominal_ts,
            false,
            None,
            None,
            self.evaluation_date,
        )
        .unwrap();
        -npv0 + npv1
    }

    /// Reference implementation of `YoYInflationCapFloorEngine::calculate`
    /// (`reference/QuantLib/ql/pricingengines/inflation/inflationcapfloorengines.cpp`).
    fn cap_floor_npv(
        &self,
        cap_floor_type: YoYCapFloorType,
        leg: &Leg,
        cap_strike: Option<Rate>,
        floor_strike: Option<Rate>,
        volatility: Volatility,
        which: usize,
    ) -> Real {
        let (vol_type, displacement) = match which {
            0 => (VolatilityType::ShiftedLognormal, 0.0),
            1 => (VolatilityType::ShiftedLognormal, 1.0),
            2 => (VolatilityType::Normal, 0.0),
            _ => panic!("unknown engine request: which = {which}"),
        };
        let vol = self.make_vol_surface(volatility, vol_type, displacement);

        let settlement = self.nominal_ts.reference_date();
        let vol_base_date = vol.base_date().unwrap();
        let zero_lag = Period::new(0, TimeUnit::Days);

        let optionlet_impl =
            |opt_type: OptionType, strike: Rate, forward: Rate, std_dev: Real, d: Real| match which
            {
                0 => black_formula(opt_type, strike, forward, std_dev, d, 0.0).unwrap(),
                1 => black_formula(opt_type, strike + 1.0, forward + 1.0, std_dev, d, 0.0).unwrap(),
                2 => bachelier_black_formula(opt_type, strike, forward, std_dev, d).unwrap(),
                _ => unreachable!(),
            };

        let mut value = 0.0;
        for cf in leg {
            let coupon = cf
                .as_any()
                .downcast_ref::<YoYInflationCoupon>()
                .expect("expected YoYInflationCoupon");
            let payment_date = coupon.date();
            if payment_date > settlement {
                let d = coupon.nominal()
                    * coupon.gearing()
                    * self.nominal_ts.discount(payment_date, false).unwrap()
                    * coupon.accrual_period();
                let fixing_date = coupon.fixing_date().unwrap();
                let forward = self.yoy_ts.yoy_rate(fixing_date, false).unwrap();

                let sqrt_time = if fixing_date > vol_base_date {
                    vol.time_from_base(fixing_date, zero_lag).unwrap().sqrt()
                } else {
                    0.0
                };

                let mut opt_val = 0.0;
                if matches!(
                    cap_floor_type,
                    YoYCapFloorType::Cap | YoYCapFloorType::Collar
                ) {
                    let strike = (cap_strike.unwrap() - coupon.spread()) / coupon.gearing();
                    let std_dev = if sqrt_time > 0.0 {
                        vol.total_variance(fixing_date, strike, zero_lag, false)
                            .unwrap()
                            .sqrt()
                    } else {
                        0.0
                    };
                    opt_val = optionlet_impl(OptionType::Call, strike, forward, std_dev, d);
                }
                if matches!(
                    cap_floor_type,
                    YoYCapFloorType::Floor | YoYCapFloorType::Collar
                ) {
                    let strike = (floor_strike.unwrap() - coupon.spread()) / coupon.gearing();
                    let std_dev = if sqrt_time > 0.0 {
                        vol.total_variance(fixing_date, strike, zero_lag, false)
                            .unwrap()
                            .sqrt()
                    } else {
                        0.0
                    };
                    let floorlet = optionlet_impl(OptionType::Put, strike, forward, std_dev, d);
                    if cap_floor_type == YoYCapFloorType::Floor {
                        opt_val = floorlet;
                    } else {
                        opt_val -= floorlet;
                    }
                }
                value += opt_val;
            }
        }
        value
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "ported QuantLib testDecomposition")]
fn test_decomposition() {
    let vars = CommonVars::new();

    let tolerance = 1e-10;
    let mut errors: Vec<String> = Vec::new();
    let floorstrike: Rate = 0.05;
    let capstrike: Rate = 0.10;
    let caps = vec![capstrike; vars.length as usize];
    let caps0: Vec<Rate> = Vec::new();
    let floors = vec![floorstrike; vars.length as usize];
    let floors0: Vec<Rate> = Vec::new();
    let gearing_p: Rate = 0.5;
    let spread_p: Spread = 0.002;
    let gearing_n: Rate = -1.5;
    let spread_n: Spread = 0.12;

    let fixed_leg = vars.make_fixed_leg(vars.start_date, vars.length);
    let float_leg = vars.make_yoy_leg(vars.start_date, vars.length, 1.0, 0.0);
    let float_leg_p = vars.make_yoy_leg(vars.start_date, vars.length, gearing_p, spread_p);
    let float_leg_n = vars.make_yoy_leg(vars.start_date, vars.length, gearing_n, spread_n);

    let npv_vanilla_base = vars.swap_npv(&fixed_leg, &float_leg);
    let npv_vanilla_p = vars.swap_npv(&fixed_leg, &float_leg_p);
    let npv_vanilla_n = vars.swap_npv(&fixed_leg, &float_leg_n);

    let which_pricer = 0;

    // Case gearing = 1 and spread = 0: Capped
    let capped_leg = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps,
        &floors0,
        vars.volatility,
        1.0,
        0.0,
    );
    let npv_capped_leg = vars.swap_npv(&fixed_leg, &capped_leg);
    let npv_cap = vars.cap_floor_npv(
        YoYCapFloorType::Cap,
        &float_leg,
        Some(capstrike),
        None,
        vars.volatility,
        which_pricer,
    );
    let error = (npv_capped_leg - (npv_vanilla_base - npv_cap)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Capped Leg (gearing=1, spread=0): capped={npv_capped_leg}, vanilla-cap={}, diff={error}",
            npv_vanilla_base - npv_cap
        ));
    }

    // Case gearing = 1 and spread = 0: Floored
    let floored_leg = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps0,
        &floors,
        vars.volatility,
        1.0,
        0.0,
    );
    let npv_floored_leg = vars.swap_npv(&fixed_leg, &floored_leg);
    let npv_floor = vars.cap_floor_npv(
        YoYCapFloorType::Floor,
        &float_leg,
        None,
        Some(floorstrike),
        vars.volatility,
        which_pricer,
    );
    let error = (npv_floored_leg - (npv_vanilla_base + npv_floor)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Floored Leg (gearing=1, spread=0): floored={npv_floored_leg}, vanilla+floor={}, diff={error}",
            npv_vanilla_base + npv_floor
        ));
    }

    // Case gearing = 1 and spread = 0: Collared
    let collared_leg = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps,
        &floors,
        vars.volatility,
        1.0,
        0.0,
    );
    let npv_collared_leg = vars.swap_npv(&fixed_leg, &collared_leg);
    let npv_collar = vars.cap_floor_npv(
        YoYCapFloorType::Collar,
        &float_leg,
        Some(capstrike),
        Some(floorstrike),
        vars.volatility,
        which_pricer,
    );
    let error = (npv_collared_leg - (npv_vanilla_base - npv_collar)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Collared Leg (gearing=1, spread=0): collared={npv_collared_leg}, vanilla-collar={}, diff={error}",
            npv_vanilla_base - npv_collar
        ));
    }

    // Capped, Positive gearing
    let capped_leg_p = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps,
        &floors0,
        vars.volatility,
        gearing_p,
        spread_p,
    );
    let npv_capped_leg = vars.swap_npv(&fixed_leg, &capped_leg_p);
    let npv_cap = vars.cap_floor_npv(
        YoYCapFloorType::Cap,
        &float_leg_p,
        Some(capstrike),
        None,
        vars.volatility,
        which_pricer,
    );
    let error = (npv_capped_leg - (npv_vanilla_p - npv_cap)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Capped Leg (positive gearing): capped={npv_capped_leg}, vanilla-cap={}, diff={error}",
            npv_vanilla_p - npv_cap
        ));
    }

    // Capped, Negative gearing
    let capped_leg_n = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps,
        &floors0,
        vars.volatility,
        gearing_n,
        spread_n,
    );
    let npv_capped_leg = vars.swap_npv(&fixed_leg, &capped_leg_n);
    let npv_floor = vars.cap_floor_npv(
        YoYCapFloorType::Floor,
        &float_leg,
        None,
        Some((capstrike - spread_n) / gearing_n),
        vars.volatility,
        which_pricer,
    );
    let error = (npv_capped_leg - (npv_vanilla_n + gearing_n * npv_floor)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Capped Leg (negative gearing): capped={npv_capped_leg}, vanilla+g*floor={}, diff={error}",
            npv_vanilla_n + gearing_n * npv_floor
        ));
    }

    // Floored, Positive gearing
    let floored_leg_p = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps0,
        &floors,
        vars.volatility,
        gearing_p,
        spread_p,
    );
    let npv_floored_leg = vars.swap_npv(&fixed_leg, &floored_leg_p);
    let npv_floor = vars.cap_floor_npv(
        YoYCapFloorType::Floor,
        &float_leg_p,
        None,
        Some(floorstrike),
        vars.volatility,
        which_pricer,
    );
    let error = (npv_floored_leg - (npv_vanilla_p + npv_floor)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Floored Leg (positive gearing): floored={npv_floored_leg}, vanilla+floor={}, diff={error}",
            npv_vanilla_p + npv_floor
        ));
    }

    // Floored, Negative gearing
    let floored_leg_n = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps0,
        &floors,
        vars.volatility,
        gearing_n,
        spread_n,
    );
    let npv_floored_leg = vars.swap_npv(&fixed_leg, &floored_leg_n);
    let npv_cap = vars.cap_floor_npv(
        YoYCapFloorType::Cap,
        &float_leg,
        Some((floorstrike - spread_n) / gearing_n),
        None,
        vars.volatility,
        which_pricer,
    );
    let error = (npv_floored_leg - (npv_vanilla_n - gearing_n * npv_cap)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Floored Leg (negative gearing): floored={npv_floored_leg}, vanilla-g*cap={}, diff={error}",
            npv_vanilla_n - gearing_n * npv_cap
        ));
    }

    // Collared, Positive gearing
    let collared_leg_p = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps,
        &floors,
        vars.volatility,
        gearing_p,
        spread_p,
    );
    let npv_collared_leg = vars.swap_npv(&fixed_leg, &collared_leg_p);
    let npv_collar = vars.cap_floor_npv(
        YoYCapFloorType::Collar,
        &float_leg_p,
        Some(capstrike),
        Some(floorstrike),
        vars.volatility,
        which_pricer,
    );
    let error = (npv_collared_leg - (npv_vanilla_p - npv_collar)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Collared Leg (positive gearing): collared={npv_collared_leg}, vanilla-collar={}, diff={error}",
            npv_vanilla_p - npv_collar
        ));
    }

    // Collared, Negative gearing
    let collared_leg_n = vars.make_yoy_cap_floored_leg(
        which_pricer,
        vars.start_date,
        vars.length,
        &caps,
        &floors,
        vars.volatility,
        gearing_n,
        spread_n,
    );
    let npv_collared_leg = vars.swap_npv(&fixed_leg, &collared_leg_n);
    let npv_collar = vars.cap_floor_npv(
        YoYCapFloorType::Collar,
        &float_leg,
        Some((floorstrike - spread_n) / gearing_n),
        Some((capstrike - spread_n) / gearing_n),
        vars.volatility,
        which_pricer,
    );
    let error = (npv_collared_leg - (npv_vanilla_n - gearing_n * npv_collar)).abs();
    if error > tolerance {
        errors.push(format!(
            "YoY Collared Leg (negative gearing): collared={npv_collared_leg}, vanilla-g*collar={}, diff={error}",
            npv_vanilla_n - gearing_n * npv_collar
        ));
    }

    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "ported QuantLib testInstrumentEquality"
)]
fn test_instrument_equality() {
    let vars = CommonVars::new();

    let lengths = [1, 2, 3, 5, 7, 10, 15, 20];
    let strikes = [0.01, 0.025, 0.029, 0.03, 0.031, 0.035, 0.07];
    let vols = [0.001, 0.005, 0.010, 0.015, 0.020];

    for which_pricer in 0..3 {
        for &length in &lengths {
            for &strike in &strikes {
                for &vol in &vols {
                    let leg = vars.make_yoy_leg(vars.evaluation_date, length, 1.0, 0.0);

                    let cap_npv = vars.cap_floor_npv(
                        YoYCapFloorType::Cap,
                        &leg,
                        Some(strike),
                        None,
                        vol,
                        which_pricer,
                    );
                    let floor_npv = vars.cap_floor_npv(
                        YoYCapFloorType::Floor,
                        &leg,
                        None,
                        Some(strike),
                        vol,
                        which_pricer,
                    );

                    let from = vars.nominal_ts.reference_date();
                    let to = from
                        .checked_add_period(Period::new(length, TimeUnit::Years))
                        .unwrap();
                    let yoy_schedule = MakeSchedule::new()
                        .from(from)
                        .to(to)
                        .with_tenor(Period::new(1, TimeUnit::Years))
                        .with_calendar(vars.calendar.clone())
                        .with_convention(BusinessDayConvention::Unadjusted)
                        .backwards()
                        .build()
                        .unwrap();

                    let swap_fixed_leg = FixedRateLeg::new(yoy_schedule.clone())
                        .with_notional(1_000_000.0)
                        .with_coupon_rate(
                            0.0,
                            vars.dc.clone(),
                            Compounding::Simple,
                            Frequency::Annual,
                        )
                        .unwrap()
                        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
                        .build()
                        .unwrap();
                    let swap_yoy_leg = YoYInflationLeg::new(
                        yoy_schedule,
                        vars.calendar.clone(),
                        Arc::clone(&vars.iir),
                        vars.observation_lag,
                        CpiInterpolationType::Flat,
                    )
                    .with_notional(1_000_000.0)
                    .with_payment_day_counter(vars.dc.clone())
                    .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
                    .with_spread(0.0)
                    .build()
                    .unwrap();
                    let swap_npv = vars.swap_npv(&swap_fixed_leg, &swap_yoy_leg);

                    let leg2 = vars.make_yoy_cap_floored_leg(
                        which_pricer,
                        from,
                        length,
                        &vec![strike; length as usize],
                        &[],
                        vol,
                        1.0,
                        0.0,
                    );
                    let leg3 = vars.make_yoy_cap_floored_leg(
                        which_pricer,
                        from,
                        length,
                        &[],
                        &vec![strike; length as usize],
                        vol,
                        1.0,
                        0.0,
                    );

                    let capped = CashFlows::npv(
                        &leg2,
                        &*vars.nominal_ts,
                        false,
                        None,
                        None,
                        vars.evaluation_date,
                    )
                    .unwrap();
                    assert!(
                        (capped - (swap_npv - cap_npv)).abs() <= 1.0e-6,
                        "capped coupon != swap(0) - cap: pricer={which_pricer}, length={length}, vol={vol}, strike={strike}, cap={cap_npv}, swap={swap_npv}, capped={capped}"
                    );

                    let floored = CashFlows::npv(
                        &leg3,
                        &*vars.nominal_ts,
                        false,
                        None,
                        None,
                        vars.evaluation_date,
                    )
                    .unwrap();
                    assert!(
                        (floored - (swap_npv + floor_npv)).abs() <= 1.0e-6,
                        "floored coupon != swap(0) + floor: pricer={which_pricer}, length={length}, vol={vol}, strike={strike}, floor={floor_npv}, swap={swap_npv}, floored={floored}"
                    );
                }
            }
        }
    }
}
