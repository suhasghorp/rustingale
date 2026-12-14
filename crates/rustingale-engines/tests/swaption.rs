//! Port of QuantLib `test-suite/swaption.cpp`.
//!
//! C++ prices at today's date; here the evaluation date is the suite's
//! 16 September 2015 (or a test's own date) and goes to the engines. C++
//! relinks curves; here each curve gets its own indexes and swaps.

use std::sync::Arc;

use rustingale_core::{Compounding, Rate, Real, SimpleQuote, Spread, Volatility};
use rustingale_engines::{
    BachelierSwaptionEngine, BlackSwaptionEngine, CashAnnuityModel, DiscountingSwapEngine, MakeOis,
    MakeSwaption, MakeVanillaSwap, SwaptionImpliedVolatility, swaption_implied_volatility,
};
use rustingale_indexes::ibor::{Eonia, Euribor};
use rustingale_indexes::swap::EuriborSwapIsdaFixA;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex};
use rustingale_instruments::{
    PricingEngine, SettlementMethod, SettlementType, SwapResults, SwapType, Swaption,
    SwaptionPriceType, SwaptionResults, VanillaSwap, VanillaSwapTerms,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{VolatilityType, ZeroSpreadedTermStructure};
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    Month, Period, Schedule, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn thirty360() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn flat(reference: Date, rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, act365()).unwrap())
}

const EXERCISES: [i32; 6] = [1, 2, 3, 5, 7, 10];
const LENGTHS: [i32; 8] = [1, 2, 3, 5, 7, 10, 15, 20];
const TYPES: [SwapType; 2] = [SwapType::Receiver, SwapType::Payer];

/// C++ `CommonVars`.
struct CommonVars {
    today: Date,
    settlement: Date,
    nominal: Real,
    calendar: Calendar,
    fixed_day_count: DayCounter,
    index: Arc<IborIndex>,
    ois_index: Arc<OvernightIndex>,
    settlement_days: i32,
    term_structure: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Euribor::new(Period::new(6, TimeUnit::Months))
            .unwrap()
            .fixing_calendar();
        let today = calendar.adjust(
            date(16, Month::September, 2015),
            BusinessDayConvention::Following,
        );
        let settlement = Self::advance_days(&calendar, today, 2);
        Self::on(today, settlement, flat(settlement, 0.05))
    }

    fn advance_days(calendar: &Calendar, date: Date, days: i32) -> Date {
        calendar
            .advance(
                date,
                days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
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
        let ois_curve: Arc<dyn YieldTermStructure> =
            Arc::new(ZeroSpreadedTermStructure::continuous(
                Arc::clone(&term_structure),
                Arc::new(SimpleQuote::new(-0.01)),
            ));
        let ois_index = Arc::new(Eonia::with_forwarding(Some(ois_curve)).into_overnight());
        Self {
            today,
            settlement,
            nominal: 1_000_000.0,
            calendar: index.fixing_calendar(),
            fixed_day_count: thirty360(),
            index,
            ois_index,
            settlement_days: 2,
            term_structure,
        }
    }

    /// The exercise `exercise` years from today and the swap start two
    /// days later.
    fn dates(&self, exercise: i32) -> (Date, Date) {
        let exercise_date = self
            .calendar
            .advance_period(
                self.today,
                years(exercise),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        (
            exercise_date,
            Self::advance_days(&self.calendar, exercise_date, self.settlement_days),
        )
    }

    fn make_swap(
        &self,
        length: i32,
        start: Date,
        fixed_rate: Rate,
        spread: Spread,
        swap_type: SwapType,
    ) -> VanillaSwap {
        MakeVanillaSwap::new(years(length), Arc::clone(&self.index), self.today)
            .with_fixed_rate(fixed_rate)
            .with_effective_date(start)
            .with_fixed_leg_tenor(years(1))
            .with_fixed_leg_day_count(self.fixed_day_count.clone())
            .with_floating_leg_spread(spread)
            .with_type(swap_type)
            .build()
            .unwrap()
    }

    fn engine(&self, vol: Volatility, model: CashAnnuityModel) -> BlackSwaptionEngine {
        BlackSwaptionEngine::new(
            Arc::clone(&self.term_structure),
            vol,
            act365(),
            0.0,
            self.today,
        )
        .with_cash_annuity_model(model)
    }

    /// C++ `makeSwaption` (the cash annuity model defaults to the swap
    /// rate there), priced.
    fn swaption_results(
        &self,
        swaption: &Swaption,
        vol: Volatility,
        model: CashAnnuityModel,
    ) -> SwaptionResults {
        self.engine(vol, model).calculate(swaption).unwrap()
    }

    fn npv(&self, swap: &VanillaSwap, exercise: Date, vol: Volatility, cash: bool) -> Real {
        let swaption = swaption(swap, exercise, cash);
        self.swaption_results(&swaption, vol, CashAnnuityModel::SwapRate)
            .value
    }

    fn swap_results(&self, swap: &VanillaSwap) -> SwapResults {
        DiscountingSwapEngine::new(Arc::clone(&self.term_structure), self.today)
            .calculate(swap)
            .unwrap()
    }
}

/// A swaption physically settled (OTC) or cash settled on the par yield
/// curve.
fn swaption(
    swap: impl Into<rustingale_instruments::SwaptionUnderlying>,
    exercise: Date,
    cash: bool,
) -> Swaption {
    let (settlement_type, method) = settlement(cash);
    Swaption::new(swap, Exercise::european(exercise), settlement_type, method).unwrap()
}

fn settlement(cash: bool) -> (SettlementType, SettlementMethod) {
    if cash {
        (SettlementType::Cash, SettlementMethod::ParYieldCurve)
    } else {
        (SettlementType::Physical, SettlementMethod::PhysicalOtc)
    }
}

// testBlackEngineCaching checks C++'s lazy-object caching: no Rust
// counterpart (engines return results, nothing is cached).

#[test]
fn test_strike_dependency() {
    let vars = CommonVars::new();
    let strikes = [0.03, 0.04, 0.05, 0.06, 0.07];
    for exercise in EXERCISES {
        let (exercise_date, start) = vars.dates(exercise);
        for length in LENGTHS {
            for swap_type in TYPES {
                for cash in [false, true] {
                    let values: Vec<Real> = strikes
                        .iter()
                        .map(|&strike| {
                            let swap = vars.make_swap(length, start, strike, 0.0, swap_type);
                            vars.npv(&swap, exercise_date, 0.20, cash)
                        })
                        .collect();
                    let ok = match swap_type {
                        SwapType::Payer => values.windows(2).all(|w| w[0] >= w[1]),
                        SwapType::Receiver => values.windows(2).all(|w| w[0] <= w[1]),
                    };
                    assert!(
                        ok,
                        "NPV of {swap_type:?} swaption (cash {cash}) moves the wrong way with the \
                         strike: exercise {exercise}y, length {length}y: {values:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_spread_dependency() {
    let vars = CommonVars::new();
    let spreads = [-0.002, -0.001, 0.0, 0.001, 0.002];
    for exercise in EXERCISES {
        let (exercise_date, start) = vars.dates(exercise);
        for length in LENGTHS {
            for swap_type in TYPES {
                for cash in [false, true] {
                    let values: Vec<Real> = spreads
                        .iter()
                        .map(|&spread| {
                            let swap = vars.make_swap(length, start, 0.06, spread, swap_type);
                            vars.npv(&swap, exercise_date, 0.20, cash)
                        })
                        .collect();
                    let ok = match swap_type {
                        SwapType::Payer => values.windows(2).all(|w| w[0] <= w[1]),
                        SwapType::Receiver => values.windows(2).all(|w| w[0] >= w[1]),
                    };
                    assert!(
                        ok,
                        "NPV of {swap_type:?} swaption (cash {cash}) moves the wrong way with the \
                         spread: exercise {exercise}y, length {length}y: {values:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_spread_treatment() {
    let vars = CommonVars::new();
    for exercise in EXERCISES {
        let (exercise_date, start) = vars.dates(exercise);
        for length in LENGTHS {
            for swap_type in TYPES {
                for spread in [-0.002, -0.001, 0.0, 0.001, 0.002] {
                    let swap = vars.make_swap(length, start, 0.06, spread, swap_type);
                    let results = vars.swap_results(&swap);
                    let correction =
                        spread * results.leg_bps(1).unwrap() / results.leg_bps(0).unwrap();
                    let equivalent =
                        vars.make_swap(length, start, 0.06 + correction, 0.0, swap_type);
                    for cash in [false, true] {
                        let (v1, v2) = (
                            vars.npv(&swap, exercise_date, 0.20, cash),
                            vars.npv(&equivalent, exercise_date, 0.20, cash),
                        );
                        assert!(
                            (v1 - v2).abs() <= 1.0e-6,
                            "wrong spread treatment (cash {cash}): exercise {exercise}y, length \
                             {length}y, {swap_type:?}, spread {spread}: {v1} vs {v2}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_cached_value() {
    let today = date(13, Month::March, 2002);
    let settlement = date(15, Month::March, 2002);
    let vars = CommonVars::on(today, settlement, flat(settlement, 0.05));
    let exercise_date = vars
        .calendar
        .advance_period(
            settlement,
            years(5),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let start = CommonVars::advance_days(&vars.calendar, exercise_date, vars.settlement_days);
    let swap = MakeVanillaSwap::new(years(10), Arc::clone(&vars.index), today)
        .with_fixed_rate(0.06)
        .with_effective_date(start)
        .with_fixed_leg_tenor(years(1))
        .with_fixed_leg_day_count(vars.fixed_day_count.clone())
        .build()
        .unwrap();
    let npv = vars.npv(&swap, exercise_date, 0.20, false);
    let cached = 0.036418158579;
    assert!(
        (npv - cached).abs() <= 1.0e-12,
        "failed to reproduce cached swaption value: {npv:.12} vs {cached}"
    );

    let ois = MakeOis::new(years(10), Arc::clone(&vars.ois_index), today)
        .with_fixed_rate(0.06)
        .with_effective_date(start)
        .with_payment_frequency(Frequency::Annual)
        .with_fixed_leg_day_count(vars.fixed_day_count.clone())
        .build()
        .unwrap();
    let npv = vars
        .swaption_results(
            &swaption(&ois, exercise_date, false),
            0.20,
            CashAnnuityModel::SwapRate,
        )
        .value;
    let cached = 0.014101075767;
    assert!(
        (npv - cached).abs() <= 1.0e-12,
        "failed to reproduce cached overnight-indexed swaption value: {npv:.12} vs {cached}"
    );
}

#[test]
fn test_vega() {
    let vars = CommonVars::new();
    let shift = 1e-8;
    for exercise in EXERCISES {
        let (exercise_date, start) = vars.dates(exercise);
        for length in LENGTHS {
            for strike in [0.03, 0.04, 0.05, 0.06, 0.07] {
                // receivers physically settled, payers cash settled
                for (h, swap_type) in TYPES.into_iter().enumerate() {
                    let cash = h == 1;
                    let swap = vars.make_swap(length, start, strike, 0.0, swap_type);
                    let swaption = swaption(&swap, exercise_date, cash);
                    for vol in [0.01, 0.20, 0.30, 0.70, 0.90] {
                        let price =
                            |v| vars.swaption_results(&swaption, v, CashAnnuityModel::SwapRate);
                        let results = price(vol);
                        let numerical =
                            (price(vol + shift).value - price(vol - shift).value) / (200.0 * shift);
                        if numerical / results.value > 1.0e-7 {
                            let analytical = results.vega / 100.0;
                            let discrepancy = (analytical - numerical).abs() / numerical;
                            assert!(
                                discrepancy <= 0.015,
                                "failed to compute swaption vega: exercise {exercise}y, length \
                                 {length}y, strike {strike}, {swap_type:?}, vol {vol}: calculated \
                                 {analytical}, expected {numerical}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_cash_settled_swaptions() {
    let vars = CommonVars::new();
    let strike = 0.05;
    let floating_convention = vars.index.business_day_convention();
    for exercise in EXERCISES {
        let (exercise_date, start) = vars.dates(exercise);
        for length in LENGTHS {
            let maturity = vars
                .calendar
                .advance_period(start, years(length), floating_convention, false)
                .unwrap();
            let float_schedule = Schedule::new(
                start,
                maturity,
                vars.index.tenor(),
                vars.calendar.clone(),
                floating_convention,
                floating_convention,
                DateGenerationRule::Forward,
                false,
                None,
                None,
            )
            .unwrap();
            let fixed_schedule = |convention| {
                Schedule::new(
                    start,
                    maturity,
                    years(1),
                    vars.calendar.clone(),
                    convention,
                    convention,
                    DateGenerationRule::Forward,
                    true,
                    None,
                    None,
                )
                .unwrap()
            };
            let cases = [
                ("u360", BusinessDayConvention::Unadjusted, thirty360()),
                ("u365", BusinessDayConvention::Unadjusted, act365()),
                (
                    "a360",
                    BusinessDayConvention::ModifiedFollowing,
                    thirty360(),
                ),
                ("a365", BusinessDayConvention::ModifiedFollowing, act365()),
            ];
            for (name, convention, dc) in cases {
                let swap = VanillaSwap::new(VanillaSwapTerms {
                    swap_type: TYPES[0],
                    nominal: vars.nominal,
                    fixed_schedule: fixed_schedule(convention),
                    fixed_rate: strike,
                    fixed_day_count: dc.clone(),
                    floating_schedule: float_schedule.clone(),
                    ibor_index: Arc::clone(&vars.index),
                    spread: 0.0,
                    floating_day_count: vars.index.day_counter().clone(),
                    payment_convention: None,
                    use_indexed_coupons: None,
                })
                .unwrap();
                let results = vars.swap_results(&swap);
                let fair_rate = swap.fair_rate(&results).unwrap();
                // a flat curve at the fair rate, compounded on the fixed leg
                let curve = FlatForward::new(
                    vars.settlement,
                    fair_rate,
                    dc,
                    Compounding::Compounded,
                    Frequency::Annual,
                )
                .unwrap();
                let mut annuity = results.leg_bps(0).unwrap() / 0.0001;
                if swap.swap_type() == SwapType::Payer {
                    annuity = -annuity;
                }
                let cash_annuity: Real = swap
                    .fixed_leg()
                    .iter()
                    .map(|cf| {
                        cf.amount(vars.today).unwrap() / strike
                            * curve.discount(cf.date(), false).unwrap()
                    })
                    .sum();
                let physical = vars.npv(&swap, exercise_date, 0.20, false);
                let cash = vars.npv(&swap, exercise_date, 0.20, true);
                let npv_ratio = cash / physical;
                let annuity_ratio = cash_annuity / annuity;
                assert!(
                    (annuity_ratio - npv_ratio).abs() <= 1e-10,
                    "{name}: exercise {exercise}y, length {length}y: annuity ratio \
                     {annuity_ratio} vs NPV ratio {npv_ratio}"
                );
            }
        }
    }
}

/// Checks the implied vol of each swaption on the swaps `make_swap` gives.
fn check_implied_volatility(
    vars: &CommonVars,
    make_swap: impl Fn(i32, Date, Rate, SwapType) -> rustingale_instruments::FixedVsFloatingSwap,
) {
    let tolerance = 1.0e-08;
    for exercise in EXERCISES {
        let (exercise_date, start) = vars.dates(exercise);
        for length in LENGTHS {
            for strike in [0.02, 0.03, 0.04, 0.05, 0.06, 0.07] {
                for swap_type in TYPES {
                    let swap = make_swap(length, start, strike, swap_type);
                    for cash in [false, true] {
                        let swaption = swaption(swap.clone(), exercise_date, cash);
                        for price_type in [SwaptionPriceType::Spot, SwaptionPriceType::Forward] {
                            let price = |vol| {
                                let r = vars.swaption_results(
                                    &swaption,
                                    vol,
                                    CashAnnuityModel::DiscountCurve,
                                );
                                match price_type {
                                    SwaptionPriceType::Spot => r.value,
                                    SwaptionPriceType::Forward => r.forward_price,
                                }
                            };
                            for vol in [0.01, 0.05, 0.10, 0.20, 0.30, 0.70, 0.90] {
                                let value = price(vol);
                                let settings = SwaptionImpliedVolatility {
                                    accuracy: tolerance,
                                    max_evaluations: 100,
                                    min_vol: 1.0e-7,
                                    max_vol: 4.0,
                                    vol_type: VolatilityType::ShiftedLognormal,
                                    displacement: 0.0,
                                    price_type,
                                    ..SwaptionImpliedVolatility::new(0.10)
                                };
                                let implied = match swaption_implied_volatility(
                                    &swaption,
                                    value,
                                    &vars.term_structure,
                                    settings,
                                    vars.today,
                                ) {
                                    Ok(implied) => implied,
                                    Err(e) => {
                                        // couldn't bracket? fine if the price ignores the vol
                                        let value2 = price(0.0);
                                        assert!(
                                            (value - value2).abs() < tolerance,
                                            "implied vol failure: exercise {exercise}y, length \
                                             {length}y, strike {strike}, {swap_type:?}, cash \
                                             {cash}, {price_type:?}, vol {vol}: {e}"
                                        );
                                        continue;
                                    }
                                };
                                if (implied - vol).abs() > tolerance {
                                    // the difference might not matter
                                    let value2 = price(implied);
                                    assert!(
                                        (value - value2).abs() <= tolerance,
                                        "implied vol failure: exercise {exercise}y, length \
                                         {length}y, strike {strike}, {swap_type:?}, cash {cash}, \
                                         {price_type:?}, vol {vol}: implied {implied}, value \
                                         {value} vs {value2}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_implied_volatility() {
    let vars = CommonVars::new();
    check_implied_volatility(&vars, |length, start, strike, swap_type| {
        vars.make_swap(length, start, strike, 0.0, swap_type).into()
    });
}

#[test]
fn test_implied_volatility_ois() {
    let vars = CommonVars::new();
    check_implied_volatility(&vars, |length, start, strike, swap_type| {
        MakeOis::new(years(length), Arc::clone(&vars.ois_index), vars.today)
            .with_fixed_rate(strike)
            .with_effective_date(start)
            .with_payment_frequency(Frequency::Annual)
            .with_fixed_leg_day_count(vars.fixed_day_count.clone())
            .with_type(swap_type)
            .build()
            .unwrap()
            .into()
    });
}

/// C++ `checkSwaptionDelta`: by the mean value theorem, the
/// finite-difference delta on a bumped projection curve lies between the
/// deltas before and after the bump.
fn check_swaption_delta(bachelier: bool) {
    let vars = CommonVars::new();
    let today = vars.today;
    let calendar = &vars.calendar;
    let bump = 1.0e-4;
    let epsilon = 1.0e-10;
    let projection_rate = 0.01;
    let discount = flat(today, 0.0085);
    let index_on = |rate: Rate| {
        Arc::new(
            Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(flat(today, rate)))
                .unwrap()
                .into_ibor(),
        )
    };
    let (index, bumped_index) = (index_on(projection_rate), index_on(projection_rate + bump));
    let methods = [
        SettlementMethod::PhysicalOtc,
        SettlementMethod::CollateralizedCashPrice,
    ];
    let settlement_types = [SettlementType::Physical, SettlementType::Cash];
    for vol in [0.0, 0.10, 0.20, 0.30, 0.70, 0.90] {
        let volatility = if bachelier { vol / 100.0 } else { vol };
        let price = |swaption: &Swaption| -> SwaptionResults {
            if bachelier {
                BachelierSwaptionEngine::new(Arc::clone(&discount), volatility, act365(), today)
                    .calculate(swaption)
                    .unwrap()
            } else {
                BlackSwaptionEngine::new(Arc::clone(&discount), volatility, act365(), 0.0, today)
                    .calculate(swaption)
                    .unwrap()
            }
        };
        for exercise in EXERCISES {
            let exercise_date = calendar
                .advance_period(
                    today,
                    years(exercise),
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap();
            let start = CommonVars::advance_days(calendar, exercise_date, 2);
            for length in LENGTHS {
                for strike in [0.03, 0.04, 0.05, 0.06, 0.07] {
                    for h in 0..TYPES.len() {
                        let underlying = |index: &Arc<IborIndex>| {
                            MakeVanillaSwap::new(years(length), Arc::clone(index), today)
                                .with_fixed_rate(strike)
                                .with_effective_date(start)
                                .with_fixed_leg_tenor(years(1))
                                .with_fixed_leg_day_count(thirty360())
                                .with_floating_leg_spread(0.0)
                                .with_type(TYPES[h])
                                .build()
                                .unwrap()
                        };
                        let fair_rate = |swap: &VanillaSwap| {
                            let results = DiscountingSwapEngine::new(Arc::clone(&discount), today)
                                .calculate(swap)
                                .unwrap();
                            swap.fair_rate(&results).unwrap()
                        };
                        let (swap, bumped_swap) = (underlying(&index), underlying(&bumped_index));
                        let make = |swap: &VanillaSwap| {
                            Swaption::new(
                                swap,
                                Exercise::european(exercise_date),
                                settlement_types[h],
                                methods[h],
                            )
                            .unwrap()
                        };
                        let (base, bumped) = (price(&make(&swap)), price(&make(&bumped_swap)));
                        let delta = base.delta * bump;
                        let bumped_delta = bumped.delta * bump;
                        let delta_bump = fair_rate(&bumped_swap) - fair_rate(&swap);
                        let approx_delta = (bumped.value - base.value) / delta_bump * bump;
                        let lower = delta.min(bumped_delta) - epsilon;
                        let upper = delta.max(bumped_delta) + epsilon;
                        assert!(
                            lower < approx_delta && approx_delta < upper,
                            "Delta test failed: vol {volatility}, exercise {exercise}y, length \
                             {length}y, strike {strike}, {:?}: delta {delta}, bumped {bumped_delta}, \
                             approx {approx_delta}",
                            TYPES[h]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_swaption_delta_in_black_model() {
    check_swaption_delta(false);
}

#[test]
fn test_swaption_delta_in_bachelier_model() {
    check_swaption_delta(true);
}

fn swap_index_vars() -> (Date, Arc<rustingale_indexes::SwapIndex>) {
    let today = date(9, Month::October, 2015);
    let index = EuriborSwapIsdaFixA::with_forwarding(years(5), Some(flat(today, 0.05)))
        .unwrap()
        .into_swap_index();
    (today, Arc::new(index))
}

#[test]
fn test_make_swaption_with_exercise_calendar() {
    // 1Y from 9 October 2015 is 10 October 2016 on TARGET but 11 October
    // on the US settlement calendar (Columbus Day)
    let (today, swap_index) = swap_index_vars();
    let target = swap_index.fixing_calendar();
    let us = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
    let mf = BusinessDayConvention::ModifiedFollowing;
    let default = MakeSwaption::new(Arc::clone(&swap_index), years(1), Some(0.05), today)
        .build()
        .unwrap();
    let default_exercise = default.exercise().dates()[0];
    let expected = target
        .advance_period(
            target.adjust(today, BusinessDayConvention::Following),
            years(1),
            mf,
            false,
        )
        .unwrap();
    assert_eq!(default_exercise, expected);
    let custom = MakeSwaption::new(Arc::clone(&swap_index), years(1), Some(0.05), today)
        .with_exercise_calendar(us.clone())
        .build()
        .unwrap();
    let custom_exercise = custom.exercise().dates()[0];
    let expected_custom = us
        .advance_period(
            us.adjust(today, BusinessDayConvention::Following),
            years(1),
            mf,
            false,
        )
        .unwrap();
    assert_eq!(custom_exercise, expected_custom);
    assert_ne!(custom_exercise, default_exercise);
    // an explicit exercise date takes precedence over the calendar
    let explicit = target
        .advance_period(
            today,
            Period::new(6, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let fixing_date = target
        .advance_period(today, years(1), BusinessDayConvention::Following, false)
        .unwrap();
    let swaption =
        MakeSwaption::from_fixing_date(Arc::clone(&swap_index), fixing_date, Some(0.05), today)
            .with_exercise_calendar(us)
            .with_exercise_date(explicit)
            .build()
            .unwrap();
    assert_eq!(swaption.exercise().dates()[0], explicit);
}

#[test]
fn test_make_swaption_fixing_date_nominal() {
    let (today, swap_index) = swap_index_vars();
    let fixing_date = swap_index
        .fixing_calendar()
        .advance_period(today, years(1), BusinessDayConvention::Following, false)
        .unwrap();
    // the nominal defaults to 1, as with an option tenor
    let swaption =
        MakeSwaption::from_fixing_date(Arc::clone(&swap_index), fixing_date, Some(0.05), today)
            .build()
            .unwrap();
    assert_eq!(swaption.underlying().nominal().unwrap(), 1.0);
    let custom = MakeSwaption::from_fixing_date(swap_index, fixing_date, Some(0.05), today)
        .with_nominal(1234.0)
        .build()
        .unwrap();
    assert_eq!(custom.underlying().nominal().unwrap(), 1234.0);
}

// ---------------------------------------------------------------------------
// Rust-only checks.

#[test]
fn test_settlement_types_and_methods() {
    use rustingale_instruments::check_settlement_consistency;
    let physical = [
        SettlementMethod::PhysicalOtc,
        SettlementMethod::PhysicalCleared,
    ];
    let cash = [
        SettlementMethod::CollateralizedCashPrice,
        SettlementMethod::ParYieldCurve,
    ];
    for method in physical {
        assert!(check_settlement_consistency(SettlementType::Physical, method).is_ok());
        let err = check_settlement_consistency(SettlementType::Cash, method)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid settlement method for cash settlement"),
            "{err}"
        );
    }
    for method in cash {
        assert!(check_settlement_consistency(SettlementType::Cash, method).is_ok());
        let err = check_settlement_consistency(SettlementType::Physical, method)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid settlement method for physical settlement"),
            "{err}"
        );
    }
    assert_eq!(SettlementType::Physical.to_string(), "Delivery");
    assert_eq!(SettlementType::Cash.to_string(), "Cash");
    let names: Vec<String> = physical
        .iter()
        .chain(&cash)
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        names,
        [
            "PhysicalOTC",
            "PhysicalCleared",
            "CollateralizedCashPrice",
            "ParYieldCurve"
        ]
    );

    let vars = CommonVars::new();
    let (exercise_date, start) = vars.dates(1);
    let swap = vars.make_swap(5, start, 0.05, 0.0, SwapType::Receiver);
    let err = Swaption::new(
        &swap,
        Exercise::european(exercise_date),
        SettlementType::Physical,
        SettlementMethod::ParYieldCurve,
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("invalid settlement method for physical settlement"),
        "{err}"
    );
    let s = Swaption::physical(&swap, Exercise::european(exercise_date));
    assert_eq!(
        (s.settlement_type(), s.settlement_method()),
        (SettlementType::Physical, SettlementMethod::PhysicalOtc)
    );
    assert_eq!(s.swap_type(), SwapType::Receiver);
    assert_eq!(s.underlying().fixed_rate(), 0.05);
    // a cleared physical swaption prices as an OTC one
    let cleared = Swaption::new(
        &swap,
        Exercise::european(exercise_date),
        SettlementType::Physical,
        SettlementMethod::PhysicalCleared,
    )
    .unwrap();
    let engine = vars.engine(0.2, CashAnnuityModel::DiscountCurve);
    assert_eq!(
        engine.calculate(&cleared).unwrap(),
        engine.calculate(&s).unwrap()
    );
}

#[test]
fn test_results_and_expiry() {
    let vars = CommonVars::new();
    let (exercise_date, start) = vars.dates(2);
    let swap = vars.make_swap(5, start, 0.05, 0.001, SwapType::Payer);
    let swaption = swaption(&swap, exercise_date, false);
    let r = vars.swaption_results(&swaption, 0.2, CashAnnuityModel::DiscountCurve);
    let swap_results = vars.swap_results(&swap);
    let correction =
        0.001 * (swap_results.leg_bps(1).unwrap() / swap_results.leg_bps(0).unwrap()).abs();
    assert!((r.spread_correction - correction).abs() < 1e-15);
    assert!((r.strike - (0.05 - correction)).abs() < 1e-15);
    assert!((r.atm_forward - (swap.fair_rate(&swap_results).unwrap() - correction)).abs() < 1e-15);
    assert!((r.annuity - swap_results.leg_bps(0).unwrap().abs() / 1e-4).abs() < 1e-6);
    let t = act365().year_fraction(vars.today, exercise_date);
    assert!((r.time_to_expiry - t).abs() < 1e-15);
    assert!((r.std_dev - 0.2 * t.sqrt()).abs() < 1e-14);
    assert!((r.implied_volatility - 0.2).abs() < 1e-14);
    let discount = vars.term_structure.discount(exercise_date, false).unwrap();
    assert!((r.forward_price - r.value / discount).abs() < 1e-12);
    assert!((r.swap_length - 5.0).abs() < 0.02, "{}", r.swap_length);
    assert_eq!(r.valuation_date, swap_results.valuation_date);
    assert!(r.delta > 0.0);
    // a receiver's delta is negative
    let receiver = vars.make_swap(5, start, 0.05, 0.0, SwapType::Receiver);
    assert!(
        vars.swaption_results(
            &swaption_of(&receiver, exercise_date),
            0.2,
            CashAnnuityModel::DiscountCurve
        )
        .delta
            < 0.0
    );
    // short swaps count as a month long
    let short = MakeVanillaSwap::new(
        Period::new(1, TimeUnit::Weeks),
        Arc::clone(&vars.index),
        vars.today,
    )
    .with_fixed_rate(0.05)
    .with_effective_date(start)
    .with_fixed_leg_tenor(Period::new(1, TimeUnit::Weeks))
    .with_floating_leg_tenor(Period::new(1, TimeUnit::Weeks))
    .build()
    .unwrap();
    let r = vars.swaption_results(
        &swaption_of(&short, exercise_date),
        0.2,
        CashAnnuityModel::DiscountCurve,
    );
    assert_eq!(r.swap_length, 1.0 / 12.0);
    // expired on the exercise date
    let engine = BlackSwaptionEngine::new(
        Arc::clone(&vars.term_structure),
        0.2,
        act365(),
        0.0,
        exercise_date,
    );
    assert!(rustingale_instruments::Instrument::is_expired(&swaption, exercise_date).unwrap());
    assert!(!rustingale_instruments::Instrument::is_expired(&swaption, exercise_date - 1).unwrap());
    assert_eq!(
        engine.calculate(&swaption).unwrap(),
        SwaptionResults::default()
    );
    let err = swaption_implied_volatility(
        &swaption,
        1.0,
        &vars.term_structure,
        SwaptionImpliedVolatility::new(0.2),
        exercise_date,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("instrument expired"), "{err}");
}

fn swaption_of(swap: &VanillaSwap, exercise: Date) -> Swaption {
    swaption(swap, exercise, false)
}

#[test]
fn test_engine_requirements() {
    let vars = CommonVars::new();
    let (exercise_date, start) = vars.dates(2);
    let swap = vars.make_swap(5, start, 0.05, 0.0, SwapType::Payer);
    let engine = vars.engine(0.2, CashAnnuityModel::DiscountCurve);
    // exercise after the swap's start
    let late = swaption_of(&swap, start + 1);
    let err = engine.calculate(&late).unwrap_err().to_string();
    assert!(
        err.contains("before exercise date")
            && err.contains("not supported in Black swaption engine"),
        "{err}"
    );
    // exercise on the swap's start is fine
    assert!(engine.calculate(&swaption_of(&swap, start)).is_ok());
    // only European exercise
    let bermudan = Swaption::physical(
        &swap,
        Exercise::bermudan(vec![exercise_date - 30, exercise_date], false).unwrap(),
    );
    let err = engine.calculate(&bermudan).unwrap_err().to_string();
    assert!(err.contains("not a European option"), "{err}");
    let err = swaption_implied_volatility(
        &bermudan,
        1.0,
        &vars.term_structure,
        SwaptionImpliedVolatility::new(0.2),
        vars.today,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("not a European option"), "{err}");
    assert_eq!(engine.cash_annuity_model(), CashAnnuityModel::DiscountCurve);
    assert_eq!(
        BlackSwaptionEngine::new(
            Arc::clone(&vars.term_structure),
            0.2,
            act365(),
            0.0,
            vars.today
        )
        .cash_annuity_model(),
        CashAnnuityModel::DiscountCurve
    );
    assert!(Arc::ptr_eq(engine.discount_curve(), &vars.term_structure));
    assert_eq!(
        engine.volatility().volatility_type(),
        VolatilityType::ShiftedLognormal
    );
}

#[test]
fn test_cash_settlement_methods() {
    let vars = CommonVars::new();
    let (exercise_date, start) = vars.dates(3);
    let swap = vars.make_swap(10, start, 0.05, 0.0, SwapType::Payer);
    let with = |settlement_type, method| {
        Swaption::new(
            &swap,
            Exercise::european(exercise_date),
            settlement_type,
            method,
        )
        .unwrap()
    };
    let physical = with(SettlementType::Physical, SettlementMethod::PhysicalOtc);
    let collateralized = with(
        SettlementType::Cash,
        SettlementMethod::CollateralizedCashPrice,
    );
    let par_yield = with(SettlementType::Cash, SettlementMethod::ParYieldCurve);
    let price = |s: &Swaption, model| vars.swaption_results(s, 0.2, model);
    // collateralized cash prices as physical
    assert_eq!(
        price(&collateralized, CashAnnuityModel::DiscountCurve),
        price(&physical, CashAnnuityModel::DiscountCurve)
    );
    // par-yield: the annuity at the forward rate, discounted from the start
    // (discount curve) or the valuation date (swap rate)
    let swap_results = vars.swap_results(&swap);
    let r = price(&par_yield, CashAnnuityModel::DiscountCurve);
    let rate = rustingale_time::InterestRate::new(
        r.atm_forward,
        thirty360(),
        Compounding::Compounded,
        Frequency::Annual,
    )
    .unwrap();
    let annuity_from = |d: Date| -> Real {
        let bps = rustingale_cashflows::CashFlows::bps_yield(
            swap.fixed_leg(),
            &rate,
            false,
            d,
            d,
            vars.today,
        )
        .unwrap();
        (bps / 1e-4).abs() * vars.term_structure.discount(d, false).unwrap()
    };
    assert!(
        (r.annuity - annuity_from(start)).abs() < 1e-8,
        "{} vs {}",
        r.annuity,
        annuity_from(start)
    );
    let valuation = swap_results.valuation_date.unwrap();
    let r2 = price(&par_yield, CashAnnuityModel::SwapRate);
    assert!((r2.annuity - annuity_from(valuation)).abs() < 1e-8);
    assert!((r.annuity - r2.annuity).abs() > 1e-6);
}

#[test]
fn test_bachelier_engine_and_implied_normal_vol() {
    let vars = CommonVars::new();
    let (exercise_date, start) = vars.dates(2);
    let swap = vars.make_swap(5, start, 0.05, 0.0, SwapType::Receiver);
    for cash in [false, true] {
        let s = swaption(&swap, exercise_date, cash);
        let engine = BachelierSwaptionEngine::new(
            Arc::clone(&vars.term_structure),
            0.0075,
            act365(),
            vars.today,
        );
        assert_eq!(
            engine.volatility().volatility_type(),
            VolatilityType::Normal
        );
        let r = engine.calculate(&s).unwrap();
        for price_type in [SwaptionPriceType::Spot, SwaptionPriceType::Forward] {
            let price = if price_type == SwaptionPriceType::Spot {
                r.value
            } else {
                r.forward_price
            };
            let settings = SwaptionImpliedVolatility {
                accuracy: 1e-12,
                vol_type: VolatilityType::Normal,
                max_vol: 0.1,
                price_type,
                ..SwaptionImpliedVolatility::new(0.01)
            };
            let implied =
                swaption_implied_volatility(&s, price, &vars.term_structure, settings, vars.today)
                    .unwrap();
            assert!((implied - 0.0075).abs() < 1e-10, "{implied}");
        }
    }
    // a displaced Black implied vol
    let s = swaption_of(&swap, exercise_date);
    let value = BlackSwaptionEngine::new(
        Arc::clone(&vars.term_structure),
        0.15,
        act365(),
        0.02,
        vars.today,
    )
    .calculate(&s)
    .unwrap()
    .value;
    let settings = SwaptionImpliedVolatility {
        accuracy: 1e-12,
        displacement: 0.02,
        ..SwaptionImpliedVolatility::new(0.1)
    };
    let implied =
        swaption_implied_volatility(&s, value, &vars.term_structure, settings, vars.today).unwrap();
    assert!((implied - 0.15).abs() < 1e-10, "{implied}");
    // the bracket and the Newton budget
    let settings = SwaptionImpliedVolatility {
        min_vol: 0.3,
        ..SwaptionImpliedVolatility::new(0.5)
    };
    assert!(
        swaption_implied_volatility(&s, value, &vars.term_structure, settings, vars.today).is_err()
    );
    let undisplaced = vars
        .swaption_results(&s, 0.15, CashAnnuityModel::DiscountCurve)
        .value;
    let settings = SwaptionImpliedVolatility {
        accuracy: 1e-10,
        max_evaluations: 8,
        ..SwaptionImpliedVolatility::new(0.1)
    };
    let implied =
        swaption_implied_volatility(&s, undisplaced, &vars.term_structure, settings, vars.today)
            .unwrap();
    assert!((implied - 0.15).abs() < 1e-9, "{implied}");
    let defaults = SwaptionImpliedVolatility::new(0.3);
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
    assert_eq!(
        (defaults.vol_type, defaults.price_type),
        (VolatilityType::ShiftedLognormal, SwaptionPriceType::Spot)
    );
}

#[test]
fn test_engines_on_surfaces() {
    use rustingale_termstructures::ConstantSwaptionVolatility;
    use rustingale_time::calendars::NullCalendar;
    let vars = CommonVars::new();
    let (exercise_date, start) = vars.dates(2);
    let swap = vars.make_swap(5, start, 0.05, 0.0, SwapType::Payer);
    let s = swaption_of(&swap, exercise_date);
    let surface =
        |vol, vol_type, shift| -> Arc<dyn rustingale_termstructures::SwaptionVolatilityStructure> {
            Arc::new(ConstantSwaptionVolatility::new(
                vars.today,
                Calendar::new(NullCalendar::new()),
                BusinessDayConvention::Following,
                vol,
                act365(),
                vol_type,
                shift,
            ))
        };
    let curve = || Arc::clone(&vars.term_structure);
    // the displacement comes from a shifted lognormal surface
    let shifted = BlackSwaptionEngine::with_surface(
        curve(),
        surface(0.2, VolatilityType::ShiftedLognormal, 0.01),
        vars.today,
    );
    let constant = BlackSwaptionEngine::new(curve(), 0.2, act365(), 0.01, vars.today);
    let (a, b) = (
        shifted.calculate(&s).unwrap(),
        constant.calculate(&s).unwrap(),
    );
    assert!((a.value - b.value).abs() < 1e-14);
    assert!(
        (b.value
            - vars
                .swaption_results(&s, 0.2, CashAnnuityModel::DiscountCurve)
                .value)
            .abs()
            > 1e-6
    );
    // and is ignored on a normal surface
    let normal = BachelierSwaptionEngine::with_surface(
        curve(),
        surface(0.0075, VolatilityType::Normal, 0.01),
        vars.today,
    )
    .with_cash_annuity_model(CashAnnuityModel::SwapRate);
    assert_eq!(normal.cash_annuity_model(), CashAnnuityModel::SwapRate);
    let c = BachelierSwaptionEngine::new(curve(), 0.0075, act365(), vars.today);
    assert!((normal.calculate(&s).unwrap().value - c.calculate(&s).unwrap().value).abs() < 1e-14);
}

#[test]
fn test_make_swaption_options() {
    let (today, swap_index) = swap_index_vars();
    // at the money without a strike
    let atm = MakeSwaption::new(Arc::clone(&swap_index), years(1), None, today)
        .build()
        .unwrap();
    let curve = Arc::clone(swap_index.forwarding_term_structure().unwrap());
    let r = BlackSwaptionEngine::new(Arc::clone(&curve), 0.2, act365(), 0.0, today)
        .calculate(&atm)
        .unwrap();
    assert!(
        (r.strike - r.atm_forward).abs() < 1e-12,
        "{} vs {}",
        r.strike,
        r.atm_forward
    );
    // the underlying follows the index's conventions
    let make = MakeSwaption::new(Arc::clone(&swap_index), years(1), Some(0.04), today);
    let fixing = make.fixing_date().unwrap();
    let swaption = make
        .clone()
        .with_underlying_type(SwapType::Receiver)
        .with_settlement_type(SettlementType::Cash)
        .with_settlement_method(SettlementMethod::CollateralizedCashPrice)
        .build()
        .unwrap();
    assert_eq!(swaption.swap_type(), SwapType::Receiver);
    assert_eq!(swaption.settlement_type(), SettlementType::Cash);
    assert_eq!(
        swaption.settlement_method(),
        SettlementMethod::CollateralizedCashPrice
    );
    let underlying = swaption.underlying();
    assert_eq!(underlying.fixed_rate(), 0.04);
    assert_eq!(
        underlying.start_date().unwrap(),
        swap_index.value_date(fixing).unwrap()
    );
    assert_eq!(underlying.fixed_schedule().tenor(), Some(years(1)));
    assert_eq!(underlying.fixed_day_count(), &thirty360());
    assert_eq!(swaption.exercise().dates(), &[fixing]);
    // the option convention rolls the tenor
    let preceding = MakeSwaption::new(
        Arc::clone(&swap_index),
        Period::new(1, TimeUnit::Months),
        Some(0.04),
        date(30, Month::October, 2015),
    )
    .with_option_convention(BusinessDayConvention::Preceding)
    .fixing_date()
    .unwrap();
    assert_eq!(preceding, date(30, Month::November, 2015));
    let sunday = MakeSwaption::new(
        Arc::clone(&swap_index),
        Period::new(1, TimeUnit::Months),
        Some(0.04),
        date(31, Month::October, 2015),
    )
    .with_option_convention(BusinessDayConvention::Preceding)
    .fixing_date()
    .unwrap();
    // 31 October 2015 is a Saturday: rolled to Monday 2 November first
    assert_eq!(sunday, date(2, Month::December, 2015));
    // par and indexed coupons
    let par = make.clone().with_at_par_coupons(true).build().unwrap();
    let indexed = make.clone().with_at_par_coupons(false).build().unwrap();
    let explicit = make
        .clone()
        .with_indexed_coupons(Some(true))
        .build()
        .unwrap();
    let amounts = |s: &Swaption| -> Vec<Real> {
        s.underlying()
            .floating_leg()
            .iter()
            .map(|cf| cf.amount(today).unwrap())
            .collect()
    };
    let (par, indexed) = (amounts(&par), amounts(&indexed));
    assert!(
        par.iter().zip(&indexed).any(|(p, i)| (p - i).abs() > 1e-12),
        "{par:?} vs {indexed:?}"
    );
    assert_eq!(indexed, amounts(&explicit));
}

#[test]
fn test_make_swaption_errors() {
    let (today, swap_index) = swap_index_vars();
    let make = MakeSwaption::new(Arc::clone(&swap_index), years(1), Some(0.04), today);
    let fixing = make.fixing_date().unwrap();
    let err = make
        .clone()
        .with_exercise_date(fixing + 1)
        .build()
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("must be less than or equal to fixing date"),
        "{err}"
    );
    let bare = Arc::new(
        EuriborSwapIsdaFixA::new(years(5))
            .unwrap()
            .into_swap_index(),
    );
    let err = MakeSwaption::new(bare, years(1), None, today)
        .build()
        .map(|_| ())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("null term structure set to this instance of"),
        "{err}"
    );
}

#[test]
fn test_make_swaption_exogenous_discount() {
    // the ATM strike uses the index's own discount curve
    let today = date(9, Month::October, 2015);
    let index = |discount: Option<Arc<dyn YieldTermStructure>>| {
        Arc::new(
            EuriborSwapIsdaFixA::with_curves(years(5), Some(flat(today, 0.05)), discount)
                .unwrap()
                .into_swap_index(),
        )
    };
    let strike = |index| {
        let swaption = MakeSwaption::new(index, years(1), None, today)
            .build()
            .unwrap();
        swaption.underlying().fixed_rate()
    };
    let own = strike(index(Some(flat(today, 0.01))));
    let same = strike(index(None));
    let forwarding_only = strike(swap_index_vars().1);
    assert_eq!(same, forwarding_only);
    assert!((own - same).abs() > 1e-8, "{own} vs {same}");
}

#[test]
fn test_make_swaption_index_conventions() {
    // a swap index whose conventions differ from MakeVanillaSwap's EUR
    // defaults: US fixing calendar, semiannual Actual/360 fixed leg
    use rustingale_currencies::EURCurrency;
    use rustingale_time::daycounters::Actual360;
    let today = date(9, Month::October, 2015);
    let us = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
    let ibor = Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(flat(today, 0.05)))
        .unwrap()
        .into_ibor();
    let index = Arc::new(rustingale_indexes::SwapIndex::new(
        "Custom",
        years(5),
        2,
        EURCurrency::new(),
        us.clone(),
        Period::new(6, TimeUnit::Months),
        BusinessDayConvention::ModifiedFollowing,
        DayCounter::new(Actual360::new()),
        ibor,
    ));
    let swaption = MakeSwaption::new(Arc::clone(&index), years(1), Some(0.04), today)
        .build()
        .unwrap();
    let underlying = swaption.underlying();
    assert_eq!(
        underlying.fixed_schedule().tenor(),
        Some(Period::new(6, TimeUnit::Months))
    );
    assert_eq!(
        underlying.fixed_day_count(),
        &DayCounter::new(Actual360::new())
    );
    assert_eq!(underlying.fixed_schedule().calendar(), &us);
    // the exercise may be on the fixing date
    let make = MakeSwaption::new(index, years(1), Some(0.04), today);
    let fixing = make.fixing_date().unwrap();
    let on_fixing = make.with_exercise_date(fixing).build().unwrap();
    assert_eq!(on_fixing.exercise().dates(), &[fixing]);
    // 31 January 2016 is a Sunday: following rolls into February
    let (_, swap_index) = swap_index_vars();
    let following = MakeSwaption::new(
        swap_index,
        Period::new(1, TimeUnit::Months),
        Some(0.04),
        date(31, Month::December, 2015),
    )
    .with_option_convention(BusinessDayConvention::Following)
    .fixing_date()
    .unwrap();
    assert_eq!(following, date(1, Month::February, 2016));
}
