//! Port of QuantLib `test-suite/capfloor.cpp`.
//!
//! The evaluation date is the test suite's default, 16 September 2015, or
//! the cached tests' 14 March 2002, and is passed to the engines. C++
//! relinks the curve the index forwards on; here each curve gets its own
//! index and leg.

use std::sync::Arc;

use rustingale_cashflows::{IborLeg, Leg};
use rustingale_core::{Integer, Rate, Real, SimpleQuote, Volatility};
use rustingale_engines::{
    BachelierCapFloorEngine, BlackCapFloorEngine, CapFloorImpliedVolatility, DiscountingSwapEngine,
    cap_floor_implied_volatility,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{
    CapFloor, CapFloorResults, CapFloorType, PricingEngine, SwapType, VanillaSwap, VanillaSwapTerms,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{ZeroSpreadedTermStructure, volatility::VolatilityType};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn flat(reference: Date, rate: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, dc).unwrap())
}

/// C++ `CommonVars`, on a given curve.
struct CommonVars {
    today: Date,
    settlement: Date,
    nominal: Real,
    convention: BusinessDayConvention,
    frequency: Frequency,
    index: Arc<IborIndex>,
    calendar: Calendar,
    fixing_days: u32,
    term_structure: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    /// The suite's default date and a flat 5% ActualActual(ISDA) curve
    /// from settlement.
    fn new() -> Self {
        let today = date(16, Month::September, 2015);
        let calendar = Euribor::new(Period::new(6, TimeUnit::Months))
            .unwrap()
            .fixing_calendar();
        let settlement = calendar
            .advance(
                today,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let curve = flat(
            settlement,
            0.05,
            DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
        );
        Self::on(today, settlement, curve)
    }

    /// The cached tests' 14 March 2002 with a curve from 18 March.
    fn cached(curve: impl FnOnce(Date) -> Arc<dyn YieldTermStructure>) -> Self {
        let today = date(14, Month::March, 2002);
        let settlement = date(18, Month::March, 2002);
        Self::on(today, settlement, curve(settlement))
    }

    fn on(today: Date, settlement: Date, term_structure: Arc<dyn YieldTermStructure>) -> Self {
        let index = Arc::new(
            Euribor::with_forwarding(
                Period::new(6, TimeUnit::Months),
                Some(Arc::clone(&term_structure)),
            )
            .unwrap()
            .into_ibor(),
        );
        Self {
            today,
            settlement,
            nominal: 100.0,
            convention: BusinessDayConvention::ModifiedFollowing,
            frequency: Frequency::Semiannual,
            calendar: index.fixing_calendar(),
            index,
            fixing_days: 2,
            term_structure,
        }
    }

    /// The same set-up on another curve.
    fn relinked(&self, term_structure: Arc<dyn YieldTermStructure>) -> Self {
        Self::on(self.today, self.settlement, term_structure)
    }

    fn schedule(&self, start: Date, length: Integer) -> Schedule {
        let end = self
            .calendar
            .advance(start, length, TimeUnit::Years, self.convention, false)
            .unwrap();
        Schedule::new(
            start,
            end,
            Period::from_frequency(self.frequency).unwrap(),
            self.calendar.clone(),
            self.convention,
            self.convention,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap()
    }

    fn make_leg(&self, start: Date, length: Integer) -> Leg {
        IborLeg::new(self.schedule(start, length), Arc::clone(&self.index))
            .with_notionals(vec![self.nominal])
            .with_payment_day_counter(self.index.day_counter().clone())
            .with_payment_adjustment(self.convention)
            .with_fixing_days(self.fixing_days)
            .build()
            .unwrap()
    }

    fn black(&self, vol: Volatility) -> BlackCapFloorEngine {
        BlackCapFloorEngine::new(
            Arc::clone(&self.term_structure),
            vol,
            DayCounter::new(Actual365Fixed::new()),
            0.0,
            self.today,
        )
    }

    fn bachelier(&self, vol: Volatility) -> BachelierCapFloorEngine {
        BachelierCapFloorEngine::new(
            Arc::clone(&self.term_structure),
            vol,
            DayCounter::new(Actual365Fixed::new()),
            self.today,
        )
    }

    #[expect(clippy::unused_self, reason = "mirrors C++ CommonVars::makeCapFloor")]
    fn make_cap_floor(&self, cap_floor_type: CapFloorType, leg: &Leg, strike: Rate) -> CapFloor {
        match cap_floor_type {
            CapFloorType::Cap => CapFloor::cap(leg.clone(), vec![strike]).unwrap(),
            CapFloorType::Floor => CapFloor::floor(leg.clone(), vec![strike]).unwrap(),
            CapFloorType::Collar => panic!("unknown cap/floor type"),
        }
    }

    /// C++ `makeCapFloor` valued with a Black or Bachelier engine.
    fn value(&self, cap_floor: &CapFloor, vol: Volatility, log_normal: bool) -> CapFloorResults {
        if log_normal {
            self.black(vol).calculate(cap_floor).unwrap()
        } else {
            self.bachelier(vol).calculate(cap_floor).unwrap()
        }
    }

    fn npv(&self, cap_floor: &CapFloor, vol: Volatility) -> Real {
        self.value(cap_floor, vol, true).value
    }

    /// A payer swap of the leg's schedule at `fixed_rate`.
    fn swap_npv(&self, start: Date, length: Integer, fixed_rate: Rate) -> Real {
        let schedule = self.schedule(start, length);
        let dc = self.index.day_counter().clone();
        let swap = VanillaSwap::new(VanillaSwapTerms {
            swap_type: SwapType::Payer,
            nominal: self.nominal,
            fixed_schedule: schedule.clone(),
            fixed_rate,
            fixed_day_count: dc.clone(),
            floating_schedule: schedule,
            ibor_index: Arc::clone(&self.index),
            spread: 0.0,
            floating_day_count: dc,
            payment_convention: None,
            use_indexed_coupons: None,
        })
        .unwrap();
        DiscountingSwapEngine::new(Arc::clone(&self.term_structure), self.today)
            .calculate(&swap)
            .unwrap()
            .value
    }
}

const TYPES: [CapFloorType; 2] = [CapFloorType::Cap, CapFloorType::Floor];

#[test]
fn test_vega() {
    let vars = CommonVars::new();
    let start = vars.term_structure.reference_date();
    let shift = 1e-8;
    let tolerance = 0.005;
    for length in [1, 2, 3, 4, 5, 6, 7, 10, 15, 20, 30] {
        let leg = vars.make_leg(start, length);
        for vol in [0.01, 0.05, 0.10, 0.15, 0.20] {
            for strike in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09] {
                for cap_floor_type in TYPES {
                    let cap_floor = vars.make_cap_floor(cap_floor_type, &leg, strike);
                    let value1 = vars.npv(&cap_floor, vol - shift);
                    let value2 = vars.npv(&cap_floor, vol + shift);
                    let numerical_vega = (value2 - value1) / (2.0 * shift);
                    if numerical_vega > 1.0e-4 {
                        let analytical_vega = vars.value(&cap_floor, vol, true).vega;
                        let discrepancy = (numerical_vega - analytical_vega).abs() / numerical_vega;
                        assert!(
                            discrepancy <= tolerance,
                            "failed to compute cap/floor vega: {cap_floor_type} length {length}, \
                             vol {vol}, strike {strike}: calculated {analytical_vega}, expected \
                             {numerical_vega}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_strike_dependency() {
    let vars = CommonVars::new();
    let start = vars.term_structure.reference_date();
    let strikes = [0.03, 0.04, 0.05, 0.06, 0.07];
    for length in [1, 2, 3, 5, 7, 10, 15, 20] {
        let leg = vars.make_leg(start, length);
        for vol in [0.01, 0.05, 0.10, 0.15, 0.20] {
            let values = |cap_floor_type| -> Vec<Real> {
                strikes
                    .iter()
                    .map(|&strike| {
                        vars.npv(&vars.make_cap_floor(cap_floor_type, &leg, strike), vol)
                    })
                    .collect()
            };
            let (caps, floors) = (values(CapFloorType::Cap), values(CapFloorType::Floor));
            assert!(
                caps.windows(2).all(|w| w[0] >= w[1]),
                "NPV is increasing with the strike in a cap: length {length}, vol {vol}: {caps:?}"
            );
            assert!(
                floors.windows(2).all(|w| w[0] <= w[1]),
                "NPV is decreasing with the strike in a floor: length {length}, vol {vol}: {floors:?}"
            );
        }
    }
}

#[test]
fn test_consistency() {
    let vars = CommonVars::new();
    let start = vars.term_structure.reference_date();
    let rates = [0.03, 0.04, 0.05, 0.06, 0.07];
    for length in [1, 2, 3, 5, 7, 10, 15, 20] {
        let leg = vars.make_leg(start, length);
        for cap_rate in rates {
            for floor_rate in rates {
                for vol in [0.01, 0.05, 0.10, 0.15, 0.20] {
                    let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, cap_rate);
                    let floor = vars.make_cap_floor(CapFloorType::Floor, &leg, floor_rate);
                    let collar =
                        CapFloor::collar(leg.clone(), vec![cap_rate], vec![floor_rate]).unwrap();
                    let (cap_npv, floor_npv, collar_npv) = (
                        vars.npv(&cap, vol),
                        vars.npv(&floor, vol),
                        vars.npv(&collar, vol),
                    );
                    assert!(
                        ((cap_npv - floor_npv) - collar_npv).abs() <= 1e-10,
                        "inconsistency between cap, floor and collar: length {length}, cap \
                         {cap_rate}, floor {floor_rate}, vol {vol}"
                    );
                    // re-composition by optionlets, two per year
                    let length = usize::try_from(length).unwrap();
                    for (instrument, npv, name) in [
                        (&cap, cap_npv, "caplet"),
                        (&floor, floor_npv, "floorlet"),
                        (&collar, collar_npv, "collarlet"),
                    ] {
                        let sum: Real = (0..length * 2)
                            .map(|m| vars.npv(&instrument.optionlet(m).unwrap(), vol))
                            .sum();
                        assert!(
                            (npv - sum).abs() <= 1e-10,
                            "sum of {name} NPVs does not equal the total"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_parity() {
    let vars = CommonVars::new();
    let start = vars.term_structure.reference_date();
    for length in [1, 2, 3, 5, 7, 10, 15, 20] {
        let leg = vars.make_leg(start, length);
        for strike in [0., 0.03, 0.04, 0.05, 0.06, 0.07] {
            let swap = vars.swap_npv(start, length, strike);
            for vol in [0.01, 0.05, 0.10, 0.15, 0.20] {
                let cap = vars.npv(&vars.make_cap_floor(CapFloorType::Cap, &leg, strike), vol);
                let floor = vars.npv(&vars.make_cap_floor(CapFloorType::Floor, &leg, strike), vol);
                assert!(
                    ((cap - floor) - swap).abs() <= 1.0e-10,
                    "put/call parity violated: length {length}, strike {strike}, vol {vol}: cap \
                     {cap}, floor {floor}, swap {swap}"
                );
            }
        }
    }
}

#[test]
fn test_atm_rate() {
    let vars = CommonVars::new();
    let start = vars.term_structure.reference_date();
    for length in [1, 2, 3, 5, 7, 10, 15, 20] {
        let leg = vars.make_leg(start, length);
        for strike in [0., 0.03, 0.04, 0.05, 0.06, 0.07] {
            let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, strike);
            let floor = vars.make_cap_floor(CapFloorType::Floor, &leg, strike);
            let cap_atm = cap.atm_rate(&*vars.term_structure, vars.today).unwrap();
            let floor_atm = floor.atm_rate(&*vars.term_structure, vars.today).unwrap();
            assert!(
                (floor_atm - cap_atm).abs() < 1.0e-10,
                "Cap ATM Rate and floor ATM Rate should be equal: {cap_atm} vs {floor_atm}"
            );
            let swap = vars.swap_npv(start, length, floor_atm);
            assert!(
                swap.abs() < 1.0e-10,
                "the NPV of a Swap struck at ATM rate is not equal to 0: length {length}: {swap}"
            );
        }
    }
}

#[test]
fn test_implied_volatility() {
    let base = CommonVars::new();
    let max_evaluations = 100;
    let tolerance = 1.0e-8;
    for length in [1, 5, 10] {
        for r in [0.02, 0.03, 0.04, 0.05, 0.06, 0.07] {
            let vars = base.relinked(flat(base.settlement, r, DayCounter::new(Actual360::new())));
            let leg = vars.make_leg(vars.settlement, length);
            for cap_floor_type in TYPES {
                for strike in [0.02, 0.03, 0.04] {
                    let cap_floor = vars.make_cap_floor(cap_floor_type, &leg, strike);
                    for v in [0.01, 0.05, 0.10, 0.20, 0.30, 0.70, 0.90] {
                        let value = vars.npv(&cap_floor, v);
                        let settings = CapFloorImpliedVolatility {
                            accuracy: tolerance,
                            max_evaluations,
                            min_vol: 10.0e-7,
                            max_vol: 4.0,
                            vol_type: VolatilityType::ShiftedLognormal,
                            displacement: 0.0,
                            ..CapFloorImpliedVolatility::new(0.10)
                        };
                        let implied = cap_floor_implied_volatility(
                            &cap_floor,
                            value,
                            &vars.term_structure,
                            settings,
                            vars.today,
                        );
                        let implied = match implied {
                            Ok(implied) => implied,
                            Err(e) => {
                                // couldn't bracket? fine if the price does not depend on the vol
                                let value2 = vars.npv(&cap_floor, 0.0);
                                assert!(
                                    (value - value2).abs() < tolerance,
                                    "implied vol failure: {cap_floor_type} length {length}, strike \
                                     {strike}, rate {r}, vol {v}: {e}"
                                );
                                continue;
                            }
                        };
                        if (implied - v).abs() > tolerance {
                            // the difference might not matter
                            let value2 = vars.npv(&cap_floor, implied);
                            assert!(
                                (value - value2).abs() <= tolerance,
                                "implied vol failure: {cap_floor_type} length {length}, strike \
                                 {strike}, rate {r}, vol {v}: implied {implied}, value {value} vs \
                                 {value2}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The cached tests' par-coupon values of a 20-year 7% cap and 3% floor
/// at 20% on a flat 5% Actual/360 curve.
const CACHED_CAP_NPV: Real = 6.87570026732;
const CACHED_FLOOR_NPV: Real = 2.65812927959;

fn cached_vars() -> CommonVars {
    CommonVars::cached(|settlement| flat(settlement, 0.05, DayCounter::new(Actual360::new())))
}

#[test]
fn test_cached_value() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 20);
    let cap = vars.npv(&vars.make_cap_floor(CapFloorType::Cap, &leg, 0.07), 0.20);
    let floor = vars.npv(&vars.make_cap_floor(CapFloorType::Floor, &leg, 0.03), 0.20);
    assert!(
        (cap - CACHED_CAP_NPV).abs() <= 1.0e-11,
        "failed to reproduce cached cap value: {cap}"
    );
    assert!(
        (floor - CACHED_FLOOR_NPV).abs() <= 1.0e-11,
        "failed to reproduce cached floor value: {floor}"
    );
}

#[test]
fn test_cached_value_from_option_lets() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 20);
    let caplets = vars.value(
        &vars.make_cap_floor(CapFloorType::Cap, &leg, 0.07),
        0.20,
        true,
    );
    let floorlets = vars.value(
        &vars.make_cap_floor(CapFloorType::Floor, &leg, 0.03),
        0.20,
        true,
    );
    assert_eq!(
        caplets.optionlets_price.len(),
        40,
        "wrong number of caplets"
    );
    let cap: Real = caplets.optionlets_price.iter().sum();
    let floor: Real = floorlets.optionlets_price.iter().sum();
    assert!(
        (cap - CACHED_CAP_NPV).abs() <= 1.0e-11,
        "failed to reproduce cached cap value from caplets: {cap}"
    );
    assert!(
        (floor - CACHED_FLOOR_NPV).abs() <= 1.0e-11,
        "failed to reproduce cached floor value from floorlets: {floor}"
    );
}

/// Checks the optionlets' deltas against finite differences of their
/// undiscounted prices on curves spread by ±1e-6 (C++ moves a spread
/// quote; here the curve, index and leg are rebuilt).
fn check_optionlets_delta(log_normal: bool, vol: Volatility) {
    let eps = 1.0e-6;
    let base_vars = cached_vars();
    let spreaded = |spread: Real| -> CommonVars {
        base_vars.relinked(Arc::new(ZeroSpreadedTermStructure::continuous(
            Arc::clone(&base_vars.term_structure),
            Arc::new(SimpleQuote::new(spread)),
        )))
    };
    let base = spreaded(0.0);
    let (up, down) = (spreaded(eps), spreaded(-eps));
    for (cap_floor_type, first) in [(CapFloorType::Cap, 1), (CapFloorType::Floor, 0)] {
        let price = |vars: &CommonVars| {
            let leg = vars.make_leg(vars.term_structure.reference_date(), 20);
            let cap_floor = vars.make_cap_floor(cap_floor_type, &leg, 0.05);
            (vars.value(&cap_floor, vol, log_normal), leg)
        };
        let (analytic, leg) = price(&base);
        let ((up, _), (down, _)) = (price(&up), price(&down));
        let n = analytic.optionlets_delta.len();
        let mut fd_delta = vec![0.0; n];
        for (i, fd) in fd_delta.iter_mut().enumerate().skip(first) {
            let c = leg[i].as_floating_coupon().unwrap();
            let accrual_factor = c.nominal() * c.accrual_period() * c.gearing();
            let (f_up, f_down) = (
                up.optionlets_atm_forward[i].unwrap(),
                down.optionlets_atm_forward[i].unwrap(),
            );
            *fd = (up.optionlets_price[i] / up.optionlets_discount_factor[i]
                - down.optionlets_price[i] / down.optionlets_discount_factor[i])
                / (f_up - f_down)
                / accrual_factor;
        }
        for (i, (analytic, fd)) in analytic.optionlets_delta.iter().zip(&fd_delta).enumerate() {
            assert!(
                (analytic - fd).abs() <= 1.0e-6,
                "{cap_floor_type}let {i}: analytic delta {analytic}, finite-difference delta {fd}"
            );
        }
    }
}

#[test]
fn test_option_lets_delta() {
    check_optionlets_delta(true, 0.20);
}

#[test]
fn test_bachelier_option_lets_delta() {
    check_optionlets_delta(false, 0.01);
}

// ---------------------------------------------------------------------------
// Rust-only checks.

#[test]
fn test_cap_floor_construction() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 2);
    let err = |r: rustingale_core::Result<CapFloor>| r.map(|_| ()).unwrap_err().to_string();
    assert!(err(CapFloor::cap(leg.clone(), Vec::new())).contains("no strikes given"));
    assert!(err(CapFloor::floor(leg.clone(), Vec::new())).contains("no strikes given"));
    assert!(
        err(CapFloor::collar(leg.clone(), Vec::new(), vec![0.03])).contains("no cap rates given")
    );
    assert!(
        err(CapFloor::collar(leg.clone(), vec![0.07], Vec::new())).contains("no floor rates given")
    );
    // the last rate repeats over the coupons
    let collar = CapFloor::collar(leg.clone(), vec![0.06, 0.07], vec![0.03]).unwrap();
    assert_eq!(collar.cap_rates(), &[0.06, 0.07, 0.07, 0.07]);
    assert_eq!(collar.floor_rates(), &[0.03; 4]);
    assert_eq!(collar.cap_floor_type(), CapFloorType::Collar);
    assert_eq!(collar.cap_floor_type().to_string(), "Collar");
    let cap = CapFloor::cap(leg.clone(), vec![0.07]).unwrap();
    assert_eq!(cap.floor_rates(), &[] as &[Rate]);
    assert_eq!(cap.floating_leg().len(), 4);
    // optionlets
    let third = collar.optionlet(2).unwrap();
    assert_eq!(third.cap_rates(), &[0.07]);
    assert_eq!(third.floor_rates(), &[0.03]);
    assert_eq!(third.floating_leg()[0].date(), leg[2].date());
    assert!(err(collar.optionlet(4)).contains("optionlet 5 does not exist, only 4"));
    // dates
    assert_eq!(cap.start_date(), Some(date(18, Month::March, 2002)));
    assert_eq!(cap.maturity_date(), Some(leg[3].date()));
    assert_eq!(
        cap.last_floating_rate_coupon().unwrap().date(),
        leg[3].date()
    );
}

#[test]
fn test_optionlets_data() {
    // strikes on the index fixing, forwards only for coupons still to pay
    let vars = cached_vars();
    let leg = IborLeg::new(
        vars.schedule(vars.term_structure.reference_date(), 2),
        Arc::clone(&vars.index),
    )
    .with_notionals(vec![100.0])
    .with_gearings(vec![2.0])
    .with_spreads(vec![0.01])
    .with_fixing_days(2)
    .build()
    .unwrap();
    let collar = CapFloor::collar(leg.clone(), vec![0.09], vec![0.03]).unwrap();
    let optionlets = collar.optionlets(vars.today).unwrap();
    assert_eq!(optionlets.len(), 4);
    let first = optionlets[0];
    assert_eq!(first.cap_rate, Some((0.09 - 0.01) / 2.0));
    assert_eq!(first.floor_rate, Some((0.03 - 0.01) / 2.0));
    assert_eq!(
        (first.gearing, first.spread, first.nominal),
        (2.0, 0.01, 100.0)
    );
    let c = leg[0].as_floating_coupon().unwrap();
    assert_eq!(first.fixing_date, c.fixing_date().unwrap());
    assert_eq!(first.start_date, c.accrual_start_date());
    assert_eq!(first.end_date, c.date());
    assert_eq!(first.accrual_time, c.accrual_period());
    assert_eq!(first.forward, Some(c.adjusted_fixing(vars.today).unwrap()));
    let cap = CapFloor::cap(leg.clone(), vec![0.09]).unwrap();
    assert_eq!(cap.optionlets(vars.today).unwrap()[0].floor_rate, None);
    // after the first payment, its forward is not needed
    let later = leg[0].date() + 1;
    for cf in &leg[..2] {
        let fixing = cf.as_floating_coupon().unwrap().fixing_date().unwrap();
        vars.index.add_fixing(fixing, 0.04, true).unwrap();
    }
    assert_eq!(cap.optionlets(later).unwrap()[0].forward, None);
    // a leg of fixed coupons cannot be capped
    let fixed = rustingale_cashflows::FixedRateLeg::new(vars.schedule(vars.settlement, 1))
        .with_notionals(vec![100.0])
        .with_coupon_rate(
            0.04,
            DayCounter::new(Actual360::new()),
            rustingale_core::Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();
    let err = CapFloor::cap(fixed, vec![0.05])
        .unwrap()
        .optionlets(vars.today)
        .unwrap_err()
        .to_string();
    assert!(err.contains("non-FloatingRateCoupon given"), "{err}");
}

#[test]
fn test_collar_results_and_past_fixings() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 5);
    let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, 0.06);
    let floor = vars.make_cap_floor(CapFloorType::Floor, &leg, 0.04);
    let collar = CapFloor::collar(leg.clone(), vec![0.06], vec![0.04]).unwrap();
    let (c, f, k) = (
        vars.value(&cap, 0.2, true),
        vars.value(&floor, 0.2, true),
        vars.value(&collar, 0.2, true),
    );
    assert!(k.optionlets_std_dev.is_none());
    assert!(c.optionlets_std_dev.is_some() && f.optionlets_std_dev.is_some());
    for i in 0..leg.len() {
        assert!(
            (k.optionlets_price[i] - (c.optionlets_price[i] - f.optionlets_price[i])).abs() < 1e-12
        );
        assert!(
            (k.optionlets_vega[i] - (c.optionlets_vega[i] - f.optionlets_vega[i])).abs() < 1e-12
        );
        assert!(
            (k.optionlets_delta[i] - (c.optionlets_delta[i] - f.optionlets_delta[i])).abs() < 1e-12
        );
    }
    assert!((k.vega - (c.vega - f.vega)).abs() < 1e-10);
    // a floorlet's delta is negative, its std dev the vol times sqrt(t)
    assert!(f.optionlets_delta[3] < 0.0);
    let std_devs = c.optionlets_std_dev.unwrap();
    let fixing = leg[3].as_floating_coupon().unwrap().fixing_date().unwrap();
    let t = DayCounter::new(Actual365Fixed::new()).year_fraction(vars.today, fixing);
    assert!((std_devs[3] - 0.2 * t.sqrt()).abs() < 1e-12);
    // a caplet fixed in the past is worth its intrinsic value: value on
    // 1 April 2003 with the past fixings set
    let later = date(1, Month::April, 2003);
    let later_settlement = date(3, Month::April, 2003);
    let later_vars = CommonVars::on(
        later,
        later_settlement,
        flat(later_settlement, 0.05, DayCounter::new(Actual360::new())),
    );
    let later_leg = later_vars.make_leg(date(18, Month::March, 2002), 5);
    for cf in &later_leg {
        let c = cf.as_floating_coupon().unwrap();
        if c.fixing_date().unwrap() < later {
            later_vars
                .index
                .add_fixing(c.fixing_date().unwrap(), 0.07, true)
                .unwrap();
        }
    }
    let later_cap = later_vars.make_cap_floor(CapFloorType::Cap, &later_leg, 0.06);
    let results = later_vars.value(&later_cap, 0.2, true);
    // paid on 18 March 2003, before the curve's reference date: discarded
    assert_eq!(results.optionlets_price[1], 0.0);
    assert_eq!(results.optionlets_discount_factor[1], 0.0);
    // fixed 14 March 2003 (7%), paid September 2003
    let c = later_leg[2].as_floating_coupon().unwrap();
    let discount = later_vars.term_structure.discount(c.date(), false).unwrap();
    let intrinsic = (0.07 - 0.06) * c.accrual_period() * 100.0 * discount;
    assert!(c.fixing_date().unwrap() < later);
    assert!(
        (results.optionlets_price[2] - intrinsic).abs() < 1e-12,
        "{} vs {intrinsic}",
        results.optionlets_price[2]
    );
    assert_eq!(results.optionlets_vega[2], 0.0);
    assert_eq!(results.optionlets_delta[2], 0.0);
}

#[test]
fn test_expired_cap_floor() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 1);
    let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, 0.05);
    // expired on the last payment date
    let after = leg.last().unwrap().date();
    assert!(rustingale_instruments::Instrument::is_expired(&cap, after).unwrap());
    assert!(!rustingale_instruments::Instrument::is_expired(&cap, after - 1).unwrap());
    let curve = flat(after, 0.05, DayCounter::new(Actual360::new()));
    for results in [
        BlackCapFloorEngine::new(
            Arc::clone(&curve),
            0.2,
            DayCounter::new(Actual365Fixed::new()),
            0.0,
            after,
        )
        .calculate(&cap)
        .unwrap(),
        BachelierCapFloorEngine::new(
            Arc::clone(&curve),
            0.01,
            DayCounter::new(Actual365Fixed::new()),
            after,
        )
        .calculate(&cap)
        .unwrap(),
    ] {
        assert_eq!(results, CapFloorResults::default());
    }
    let err = cap_floor_implied_volatility(
        &cap,
        1.0,
        &curve,
        CapFloorImpliedVolatility::new(0.1),
        after,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("instrument expired"), "{err}");
}

#[test]
fn test_engines_on_surfaces_and_displacement() {
    use rustingale_termstructures::volatility::ConstantOptionletVolatility;
    use rustingale_time::calendars::NullCalendar;
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 5);
    let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, 0.05);
    let surface =
        |vol_type,
         displacement|
         -> Arc<dyn rustingale_termstructures::volatility::OptionletVolatilityStructure> {
            Arc::new(ConstantOptionletVolatility::new(
                vars.today,
                Calendar::new(NullCalendar::new()),
                BusinessDayConvention::Following,
                0.2,
                DayCounter::new(Actual365Fixed::new()),
                vol_type,
                displacement,
            ))
        };
    let curve = Arc::clone(&vars.term_structure);
    // a shifted lognormal surface prices as the constant engine
    let shifted = surface(VolatilityType::ShiftedLognormal, 0.01);
    let engine = BlackCapFloorEngine::with_surface(
        Arc::clone(&curve),
        Arc::clone(&shifted),
        None,
        vars.today,
    )
    .unwrap();
    assert_eq!(engine.displacement(), 0.01);
    let constant = BlackCapFloorEngine::new(
        Arc::clone(&curve),
        0.2,
        DayCounter::new(Actual365Fixed::new()),
        0.01,
        vars.today,
    );
    let (a, b) = (
        engine.calculate(&cap).unwrap(),
        constant.calculate(&cap).unwrap(),
    );
    assert!((a.value - b.value).abs() < 1e-12);
    // the displacement moves the price
    assert!((b.value - vars.npv(&cap, 0.2)).abs() > 1e-6);
    assert!(
        BlackCapFloorEngine::with_surface(
            Arc::clone(&curve),
            Arc::clone(&shifted),
            Some(0.01),
            vars.today
        )
        .is_ok()
    );
    let err = BlackCapFloorEngine::with_surface(
        Arc::clone(&curve),
        Arc::clone(&shifted),
        Some(0.02),
        vars.today,
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("Displacement used for stripping and provided for pricing differ"),
        "{err}"
    );
    let normal = surface(VolatilityType::Normal, 0.0);
    let err = BlackCapFloorEngine::with_surface(
        Arc::clone(&curve),
        Arc::clone(&normal),
        None,
        vars.today,
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("should only be used for vol surfaces stripped with shifted log normal"),
        "{err}"
    );
    let err = BachelierCapFloorEngine::with_surface(Arc::clone(&curve), shifted, vars.today)
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("should only be used for vol surfaces stripped with normal"),
        "{err}"
    );
    let bachelier =
        BachelierCapFloorEngine::with_surface(Arc::clone(&curve), normal, vars.today).unwrap();
    let c = BachelierCapFloorEngine::new(
        curve,
        0.2,
        DayCounter::new(Actual365Fixed::new()),
        vars.today,
    );
    assert!(
        (bachelier.calculate(&cap).unwrap().value - c.calculate(&cap).unwrap().value).abs() < 1e-12
    );
}

#[test]
fn test_implied_normal_volatility() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 5);
    for (cap_floor_type, strike) in [(CapFloorType::Cap, 0.05), (CapFloorType::Floor, 0.06)] {
        let cap_floor = vars.make_cap_floor(cap_floor_type, &leg, strike);
        let value = vars.value(&cap_floor, 0.0075, false).value;
        let settings = CapFloorImpliedVolatility {
            accuracy: 1e-12,
            vol_type: VolatilityType::Normal,
            max_vol: 0.1,
            ..CapFloorImpliedVolatility::new(0.01)
        };
        let implied = cap_floor_implied_volatility(
            &cap_floor,
            value,
            &vars.term_structure,
            settings,
            vars.today,
        )
        .unwrap();
        assert!(
            (implied - 0.0075).abs() < 1e-10,
            "{cap_floor_type}: {implied}"
        );
    }
    // a displaced lognormal implied vol
    let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, 0.05);
    let value = BlackCapFloorEngine::new(
        Arc::clone(&vars.term_structure),
        0.15,
        DayCounter::new(Actual365Fixed::new()),
        0.02,
        vars.today,
    )
    .calculate(&cap)
    .unwrap()
    .value;
    let settings = CapFloorImpliedVolatility {
        accuracy: 1e-12,
        displacement: 0.02,
        ..CapFloorImpliedVolatility::new(0.1)
    };
    let implied =
        cap_floor_implied_volatility(&cap, value, &vars.term_structure, settings, vars.today)
            .unwrap();
    assert!((implied - 0.15).abs() < 1e-10, "{implied}");
    let defaults = CapFloorImpliedVolatility::new(0.3);
    assert_eq!(
        (
            defaults.accuracy,
            defaults.max_evaluations,
            defaults.min_vol,
            defaults.max_vol,
            defaults.displacement
        ),
        (1.0e-4, 100, 1.0e-7, 4.0, 0.0)
    );
    assert_eq!(defaults.vol_type, VolatilityType::ShiftedLognormal);
}

#[test]
fn test_geared_leg_and_payment_on_settlement() {
    // a cap on 2 × Euribor + 1% at 9% is twice a cap on Euribor at 4%
    let vars = cached_vars();
    let schedule = vars.schedule(vars.term_structure.reference_date(), 5);
    let geared = IborLeg::new(schedule, Arc::clone(&vars.index))
        .with_notionals(vec![100.0])
        .with_payment_day_counter(vars.index.day_counter().clone())
        .with_payment_adjustment(vars.convention)
        .with_gearings(vec![2.0])
        .with_spreads(vec![0.01])
        .with_fixing_days(2)
        .build()
        .unwrap();
    let plain = vars.make_leg(vars.term_structure.reference_date(), 5);
    let geared_cap = vars.value(&CapFloor::cap(geared, vec![0.09]).unwrap(), 0.2, true);
    let plain_cap = vars.value(
        &vars.make_cap_floor(CapFloorType::Cap, &plain, 0.04),
        0.2,
        true,
    );
    assert!(
        (geared_cap.value - 2.0 * plain_cap.value).abs() < 1e-10,
        "{} vs {}",
        geared_cap.value,
        2.0 * plain_cap.value
    );
    // a coupon paid on the curve's reference date is discarded
    let today = date(14, Month::March, 2003);
    let settlement = date(18, Month::March, 2003);
    let later = CommonVars::on(
        today,
        settlement,
        flat(settlement, 0.05, DayCounter::new(Actual360::new())),
    );
    let leg = later.make_leg(date(18, Month::March, 2002), 2);
    assert_eq!(leg[1].date(), settlement);
    for cf in &leg {
        let fixing = cf.as_floating_coupon().unwrap().fixing_date().unwrap();
        if fixing <= today {
            later.index.add_fixing(fixing, 0.07, true).unwrap();
        }
    }
    let results = later.value(
        &later.make_cap_floor(CapFloorType::Cap, &leg, 0.06),
        0.2,
        true,
    );
    assert_eq!(results.optionlets_price[1], 0.0);
    assert!(results.optionlets_price[2] > 0.0);
}

#[test]
fn test_implied_volatility_bracket_and_budget() {
    let vars = cached_vars();
    let leg = vars.make_leg(vars.term_structure.reference_date(), 5);
    let cap = vars.make_cap_floor(CapFloorType::Cap, &leg, 0.05);
    let value = vars.npv(&cap, 0.15);
    // the vol lies below the bracket
    let settings = CapFloorImpliedVolatility {
        min_vol: 0.3,
        ..CapFloorImpliedVolatility::new(0.5)
    };
    assert!(
        cap_floor_implied_volatility(&cap, value, &vars.term_structure, settings, vars.today)
            .is_err()
    );
    // Newton steps on the vega converge in a few evaluations
    let settings = CapFloorImpliedVolatility {
        accuracy: 1e-10,
        max_evaluations: 8,
        ..CapFloorImpliedVolatility::new(0.1)
    };
    let implied =
        cap_floor_implied_volatility(&cap, value, &vars.term_structure, settings, vars.today)
            .unwrap();
    assert!((implied - 0.15).abs() < 1e-9, "{implied}");
}
