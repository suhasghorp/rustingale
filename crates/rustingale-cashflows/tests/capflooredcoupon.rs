//! Integration tests ported from QuantLib C++ `test-suite/capflooredcoupon.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlow, CashFlows, Coupon, FloatingRateCoupon,
    FloatingRateCouponPricer, IborCoupon, IborLeg, Leg, set_coupon_pricer,
};
use rustingale_core::{Compounding, Natural, OptionType, Rate, Real};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, USDLibor};
use rustingale_termstructures::{
    ConstantOptionletVolatility, FlatForward, OptionletVolatilityStructure, VolatilityType,
    YieldTermStructure, black_formula,
};
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    Schedule, TimeUnit,
};

struct CommonVars {
    today: Date,
    start_date: Date,
    settlement: Date,
    cal: Calendar,
    term_structure: Arc<dyn YieldTermStructure>,
    index: Arc<IborIndex>,
    pricer: Arc<dyn FloatingRateCouponPricer>,
    optionlet_vol: Arc<dyn OptionletVolatilityStructure>,
}

impl CommonVars {
    fn new(volatility: Real) -> Self {
        let length = 20;
        let fixing_days: Natural = 2;
        let cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
        let today = cal.adjust(
            Date::new(14, Month::March, 2006).unwrap(),
            BusinessDayConvention::Following,
        );
        let settlement = cal
            .advance(
                today,
                fixing_days as i32,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let start_date = settlement;
        let _ = length;

        let term_structure: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::new(
                settlement,
                0.05,
                DayCounter::new(Actual360::new()),
                Compounding::Continuous,
                Frequency::NoFrequency,
            )
            .unwrap(),
        );
        let index = Arc::new(
            USDLibor::with_forwarding(
                Period::new(3, TimeUnit::Months),
                Some(Arc::clone(&term_structure)),
            )
            .unwrap()
            .into_ibor(),
        );
        let optionlet_vol: Arc<dyn OptionletVolatilityStructure> =
            Arc::new(ConstantOptionletVolatility::new(
                settlement,
                cal.clone(),
                BusinessDayConvention::Following,
                volatility,
                DayCounter::new(Actual365Fixed::new()),
                VolatilityType::ShiftedLognormal,
                0.0,
            ));
        let pricer: Arc<dyn FloatingRateCouponPricer> =
            Arc::new(BlackIborCouponPricer::new(Some(Arc::clone(&optionlet_vol))));

        Self {
            today,
            start_date,
            settlement,
            cal,
            term_structure,
            index,
            pricer,
            optionlet_vol,
        }
    }

    fn make_schedule(&self, length_years: i32) -> Schedule {
        let end_date = self
            .cal
            .advance_period(
                self.start_date,
                Period::new(length_years, TimeUnit::Years),
                BusinessDayConvention::Unadjusted,
                false,
            )
            .unwrap();
        MakeSchedule::new()
            .from(self.start_date)
            .to(end_date)
            .with_tenor(self.index.tenor())
            .with_calendar(self.cal.clone())
            .with_convention(self.index.business_day_convention())
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .forwards()
            .build()
            .unwrap()
    }

    fn make_float_leg(
        &self,
        schedule: Schedule,
        gearing: Real,
        spread: Real,
        notional: Real,
    ) -> Leg {
        let leg = IborLeg::new(schedule, Arc::clone(&self.index))
            .with_notional(notional)
            .with_payment_day_counter(self.index.day_counter().clone())
            .with_payment_adjustment(BusinessDayConvention::Following)
            .with_fixing_days(self.index.fixing_days())
            .with_gearing(gearing)
            .with_spread(spread)
            .build()
            .unwrap();
        set_coupon_pricer(&leg, Arc::clone(&self.pricer)).unwrap();
        leg
    }

    fn make_capfloored_leg(
        &self,
        schedule: Schedule,
        gearing: Real,
        spread: Real,
        cap: Option<Rate>,
        floor: Option<Rate>,
        notional: Real,
    ) -> Leg {
        let mut builder = IborLeg::new(schedule, Arc::clone(&self.index))
            .with_notional(notional)
            .with_payment_day_counter(self.index.day_counter().clone())
            .with_payment_adjustment(BusinessDayConvention::Following)
            .with_fixing_days(self.index.fixing_days())
            .with_gearing(gearing)
            .with_spread(spread);
        if let Some(c) = cap {
            builder = builder.with_cap(c);
        }
        if let Some(fl) = floor {
            builder = builder.with_floor(fl);
        }
        let leg = builder.build().unwrap();
        set_coupon_pricer(&leg, Arc::clone(&self.pricer)).unwrap();
        leg
    }

    /// Reference Black cap/floor NPV (matching `BlackCapFloorEngine` on a floating leg).
    fn black_cap_or_floor_npv(
        &self,
        float_leg: &Leg,
        option_type: OptionType,
        strike: Rate,
    ) -> Real {
        let mut npv = 0.0;
        for cf in float_leg {
            let ibor = cf.as_any().downcast_ref::<IborCoupon>().unwrap();
            let fixing_date = ibor.fixing_date().unwrap();
            let pay_date = ibor.date();
            let df = self.term_structure.discount(pay_date, false).unwrap();
            let accrual = ibor.accrual_period();
            let nominal = ibor.nominal();
            let fwd = ibor.index_fixing(self.today).unwrap();
            let value = if fixing_date <= self.today {
                match option_type {
                    OptionType::Call => (fwd - strike).max(0.0),
                    OptionType::Put => (strike - fwd).max(0.0),
                }
            } else if strike <= 0.0 {
                match option_type {
                    OptionType::Call => (fwd - strike).max(0.0),
                    OptionType::Put => 0.0,
                }
            } else {
                let var = self
                    .optionlet_vol
                    .black_variance(fixing_date, strike, false)
                    .unwrap();
                black_formula(option_type, strike, fwd, var.sqrt(), 1.0, 0.0).unwrap()
            };
            npv += nominal * accrual * df * value;
        }
        npv
    }
}

#[test]
fn test_large_rates() {
    let vars = CommonVars::new(0.20);
    let length = 20;
    let notional = 1.0;
    let schedule = vars.make_schedule(length);

    // Base floating leg vs large-strike cap / low-strike floor (almost equal to vanilla swaplet)
    let float_leg = vars.make_float_leg(schedule.clone(), 1.0, 0.0, notional);
    let capped_leg =
        vars.make_capfloored_leg(schedule.clone(), 1.0, 0.0, Some(100.0), None, notional);
    let floored_leg = vars.make_capfloored_leg(schedule, 1.0, 0.0, None, Some(-100.0), notional);

    let float_npv = CashFlows::npv(
        &float_leg,
        &*vars.term_structure,
        false,
        Some(vars.settlement),
        None,
        vars.today,
    )
    .unwrap();
    let capped_npv = CashFlows::npv(
        &capped_leg,
        &*vars.term_structure,
        false,
        Some(vars.settlement),
        None,
        vars.today,
    )
    .unwrap();
    let floored_npv = CashFlows::npv(
        &floored_leg,
        &*vars.term_structure,
        false,
        Some(vars.settlement),
        None,
        vars.today,
    )
    .unwrap();

    assert!(
        (float_npv - capped_npv).abs() < 1e-12,
        "float_npv={float_npv}, capped_npv={capped_npv}"
    );
    assert!(
        (float_npv - floored_npv).abs() < 1e-12,
        "float_npv={float_npv}, floored_npv={floored_npv}"
    );
}

#[test]
#[expect(clippy::too_many_lines, reason = "ported QuantLib testDecomposition")]
fn test_decomposition() {
    let vars = CommonVars::new(0.20);
    let length = 10;
    let notional = 100.0;
    let schedule = vars.make_schedule(length);

    let gearings = [1.0, -1.0, 2.0, -2.0];
    let spreads = [0.0, 0.01, -0.01];
    let cap_strike = 0.08;
    let floor_strike = 0.02;

    for &g in &gearings {
        for &s in &spreads {
            let float_leg = vars.make_float_leg(schedule.clone(), g, s, notional);
            let float_npv = CashFlows::npv(
                &float_leg,
                &*vars.term_structure,
                false,
                Some(vars.settlement),
                None,
                vars.today,
            )
            .unwrap();

            let eff_cap = (cap_strike - s) / g;
            let eff_floor = (floor_strike - s) / g;

            // 1. Capped leg
            let capped_leg =
                vars.make_capfloored_leg(schedule.clone(), g, s, Some(cap_strike), None, notional);
            let capped_npv = CashFlows::npv(
                &capped_leg,
                &*vars.term_structure,
                false,
                Some(vars.settlement),
                None,
                vars.today,
            )
            .unwrap();

            // 2. Floored leg
            let floored_leg = vars.make_capfloored_leg(
                schedule.clone(),
                g,
                s,
                None,
                Some(floor_strike),
                notional,
            );
            let floored_npv = CashFlows::npv(
                &floored_leg,
                &*vars.term_structure,
                false,
                Some(vars.settlement),
                None,
                vars.today,
            )
            .unwrap();

            // 3. Collared leg
            let collared_leg = vars.make_capfloored_leg(
                schedule.clone(),
                g,
                s,
                Some(cap_strike),
                Some(floor_strike),
                notional,
            );
            let collared_npv = CashFlows::npv(
                &collared_leg,
                &*vars.term_structure,
                false,
                Some(vars.settlement),
                None,
                vars.today,
            )
            .unwrap();

            // Decompose using Black optionlet valuation on underlying floating leg:
            // When gearing > 0:
            //   capped   = float - gearing * Call(eff_cap)
            //   floored  = float + gearing * Put(eff_floor)
            //   collared = float + gearing * Put(eff_floor) - gearing * Call(eff_cap)
            // When gearing < 0:
            //   capped   = float - |gearing| * Put(eff_cap)    [= float + g * Put(eff_cap)]
            //   floored  = float + |gearing| * Call(eff_floor) [= float - g * Call(eff_floor)]
            //   collared = float + |gearing| * Call(eff_floor) - |gearing| * Put(eff_cap)
            let (expected_capped, expected_floored, expected_collared) = if g > 0.0 {
                let cap_opt =
                    g * vars.black_cap_or_floor_npv(&float_leg, OptionType::Call, eff_cap);
                let flr_opt =
                    g * vars.black_cap_or_floor_npv(&float_leg, OptionType::Put, eff_floor);
                (
                    float_npv - cap_opt,
                    float_npv + flr_opt,
                    float_npv + flr_opt - cap_opt,
                )
            } else {
                let cap_opt =
                    (-g) * vars.black_cap_or_floor_npv(&float_leg, OptionType::Put, eff_cap);
                let flr_opt =
                    (-g) * vars.black_cap_or_floor_npv(&float_leg, OptionType::Call, eff_floor);
                (
                    float_npv - cap_opt,
                    float_npv + flr_opt,
                    float_npv + flr_opt - cap_opt,
                )
            };

            let _ = vars.index.name();
            assert!(
                (capped_npv - expected_capped).abs() < 1e-10,
                "g={g}, s={s}: capped_npv={capped_npv}, expected={expected_capped}"
            );
            assert!(
                (floored_npv - expected_floored).abs() < 1e-10,
                "g={g}, s={s}: floored_npv={floored_npv}, expected={expected_floored}"
            );
            assert!(
                (collared_npv - expected_collared).abs() < 1e-10,
                "g={g}, s={s}: collared_npv={collared_npv}, expected={expected_collared}"
            );
        }
    }
}
