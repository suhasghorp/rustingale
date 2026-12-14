//! Port of QuantLib `test-suite/overnightindexedswap.cpp`.
//!
//! C++ relinks the ESTR curve handle and sets the global evaluation date;
//! here each scenario builds its own curve, index and engine, and the
//! evaluation date goes to `MakeOis` and the engine.

use std::sync::Arc;

use rustingale_cashflows::{
    ArithmeticAveragedOvernightIndexedCouponPricer, CashFlow, Coupon, FloatingRateCoupon,
    FloatingRateCouponPricer, OvernightIndexedCoupon, set_coupon_pricer,
};
use rustingale_core::{Integer, Natural, Quote, Rate, Real, Rounding, SimpleQuote, Spread};
use rustingale_engines::{
    DepositRateHelper, DiscountingSwapEngine, MakeOis, OisRateHelper, OisRateHelperTerms,
    OisSchedule,
};
use rustingale_indexes::ibor::{
    Aonia, Corra, Destr, Eonia, Estr, Euribor3M, FedFunds, Kofr, Nzocr, Saron, Sofr, Sonia, Swestr,
    Tonar,
};
use rustingale_indexes::{
    FixingHistory, Index, InterestRateIndex, OvernightIndex, RateAveragingType,
};
use rustingale_instruments::{
    NonstandardSwap, OvernightIndexedSwap, OvernightIndexedSwapTerms, PricingEngine, SwapResults,
    SwapType,
};
use rustingale_math::interpolations::{BackwardFlat, LogCubic, LogLinear};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::{
    FlatForward, PiecewiseYieldCurve, YieldBootstrapSolver, YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, NullCalendar, Target, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit,
};

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

/// C++ `CommonVars`.
struct CommonVars {
    today: Date,
    settlement: Date,
    nominal: Real,
    calendar: Calendar,
    estr_index: Arc<OvernightIndex>,
    estr_curve: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let today = Date::new(5, Month::February, 2009).unwrap();
        Self::with_curve(|_, _| {
            Arc::new(
                FlatForward::continuous(today, 0.05, DayCounter::new(Actual365Fixed::new()))
                    .unwrap(),
            )
        })
    }

    /// The market with the ESTR curve `curve(today, settlement)`.
    fn with_curve(curve: impl Fn(Date, Date) -> Arc<dyn YieldTermStructure>) -> Self {
        let today = Date::new(5, Month::February, 2009).unwrap();
        let calendar = Estr::new().fixing_calendar();
        let settlement = calendar
            .advance(
                today,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let estr_curve = curve(today, settlement);
        let estr_index = Arc::new(
            Estr::with_forwarding(Some(Arc::clone(&estr_curve)))
                .with_fixing_history(FixingHistory::new())
                .into_overnight(),
        );
        Self {
            today,
            settlement,
            nominal: 100.0,
            calendar,
            estr_index,
            estr_curve,
        }
    }

    #[expect(clippy::too_many_arguments, reason = "C++ makeSwap's arguments")]
    fn make_swap_full(
        &self,
        length: Period,
        fixed_rate: Rate,
        spread: Spread,
        telescopic_value_dates: bool,
        effective_date: Option<Date>,
        payment_lag: Integer,
        averaging_method: RateAveragingType,
        rounding_precision: Option<Integer>,
    ) -> OvernightIndexedSwap {
        MakeOis::new(length, Arc::clone(&self.estr_index), self.today)
            .with_fixed_rate(fixed_rate)
            .with_effective_date(effective_date.unwrap_or(self.settlement))
            .with_overnight_leg_spread(spread)
            .with_nominal(self.nominal)
            .with_payment_lag(payment_lag)
            .with_discounting_term_structure(Arc::clone(&self.estr_curve))
            .with_telescopic_value_dates(telescopic_value_dates)
            .with_averaging_method(averaging_method)
            .with_rounding_precision(rounding_precision)
            .build()
            .unwrap()
    }

    fn make_swap(
        &self,
        length: Period,
        fixed_rate: Rate,
        spread: Spread,
        telescopic_value_dates: bool,
    ) -> OvernightIndexedSwap {
        self.make_swap_full(
            length,
            fixed_rate,
            spread,
            telescopic_value_dates,
            None,
            0,
            RateAveragingType::Compound,
            None,
        )
    }

    fn price(&self, swap: &OvernightIndexedSwap) -> SwapResults {
        DiscountingSwapEngine::new(Arc::clone(&self.estr_curve), self.today)
            .calculate(swap)
            .unwrap()
    }

    fn fair_rate(&self, swap: &OvernightIndexedSwap) -> Rate {
        swap.fair_rate(&self.price(swap)).unwrap()
    }

    fn fair_spread(&self, swap: &OvernightIndexedSwap) -> Spread {
        swap.fair_spread(&self.price(swap)).unwrap()
    }

    fn npv(&self, swap: &OvernightIndexedSwap) -> Real {
        self.price(swap).value
    }
}

const LENGTHS: [i32; 5] = [1, 2, 5, 10, 20];

#[test]
fn test_fair_rate() {
    let vars = CommonVars::new();
    for length in LENGTHS.map(years) {
        for spread in [-0.001, -0.01, 0.0, 0.01, 0.001] {
            let swap = vars.make_swap(length, 0.0, spread, false);
            let swap2 = vars.make_swap(length, 0.0, spread, true);
            let fair = vars.fair_rate(&swap);
            let fair2 = vars.fair_rate(&swap2);
            assert!(
                (fair - fair2).abs() <= 1.0e-10,
                "{length}, spread {spread}: fair rates {fair} and {fair2} differ"
            );
            for telescopic in [false, true] {
                let npv = vars.npv(&vars.make_swap(length, fair, spread, telescopic));
                assert!(
                    npv.abs() <= 1.0e-10,
                    "{length}, spread {spread}, telescopic {telescopic}: NPV {npv}"
                );
            }
        }
    }
}

#[test]
fn test_fair_spread() {
    let vars = CommonVars::new();
    for length in LENGTHS.map(years) {
        for rate in [0.04, 0.05, 0.06, 0.07] {
            let fair = vars.fair_spread(&vars.make_swap(length, rate, 0.0, false));
            let fair2 = vars.fair_spread(&vars.make_swap(length, rate, 0.0, true));
            assert!(
                (fair - fair2).abs() <= 1.0e-10,
                "{length}, rate {rate}: fair spreads {fair} and {fair2} differ"
            );
            for telescopic in [false, true] {
                let npv = vars.npv(&vars.make_swap(length, rate, fair, telescopic));
                assert!(
                    npv.abs() <= 1.0e-10,
                    "{length}, rate {rate}, telescopic {telescopic}: NPV {npv}"
                );
            }
        }
    }
}

#[test]
fn test_cached_value() {
    let flat = 0.05;
    let vars = CommonVars::with_curve(|_, settlement| {
        Arc::new(
            FlatForward::continuous(settlement, flat, DayCounter::new(Actual360::new())).unwrap(),
        )
    });
    let fixed_rate = flat.exp() - 1.0;
    let cached_npv = 0.001_730_450_147;
    for telescopic in [false, true] {
        let npv = vars.npv(&vars.make_swap(years(1), fixed_rate, 0.0, telescopic));
        assert!(
            (npv - cached_npv).abs() <= 1.0e-11,
            "telescopic {telescopic}: expected {cached_npv:.12}, calculated {npv:.12}"
        );
    }
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

#[test]
fn test_seasoned_swaps() {
    let vars = CommonVars::new();
    let effective_date = date(2, Month::February, 2009);
    // fake fixings
    for (day, fixing) in [(2, 0.0010), (3, 0.0011), (4, 0.0012), (5, 0.0013)] {
        vars.estr_index
            .add_fixing(date(day, Month::February, 2009), fixing, false)
            .unwrap();
    }
    for length in LENGTHS.map(years) {
        for spread in [-0.001, -0.01, 0.0, 0.01, 0.001] {
            let npv = |telescopic| {
                vars.npv(&vars.make_swap_full(
                    length,
                    0.0,
                    spread,
                    telescopic,
                    Some(effective_date),
                    0,
                    RateAveragingType::Compound,
                    None,
                ))
            };
            let (plain, telescopic) = (npv(false), npv(true));
            assert!(
                (plain - telescopic).abs() <= 1.0e-10,
                "{length}, spread {spread}: NPVs {plain} and {telescopic} differ"
            );
        }
    }
}

#[test]
fn test_constructors_and_nominals() {
    let vars = CommonVars::new();
    let spot = vars
        .calendar
        .advance(
            vars.today,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let nominal = 100_000.0;
    let schedule = |frequency| {
        MakeSchedule::new()
            .from(spot)
            .to(vars
                .calendar
                .advance(
                    spot,
                    2,
                    TimeUnit::Years,
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap())
            .with_calendar(vars.calendar.clone())
            .with_frequency(frequency)
            .unwrap()
            .build()
            .unwrap()
    };
    let annual = schedule(Frequency::Annual);
    let semiannual = schedule(Frequency::Semiannual);
    let ois = |fixed_nominals: Vec<Real>, overnight_nominals: Vec<Real>, overnight_schedule| {
        let mut terms = OvernightIndexedSwapTerms::new(
            SwapType::Payer,
            nominal,
            annual.clone(),
            0.03,
            DayCounter::new(Actual360::new()),
            Arc::clone(&vars.estr_index),
        );
        terms.fixed_nominals = fixed_nominals;
        terms.overnight_nominals = overnight_nominals;
        terms.overnight_schedule = overnight_schedule;
        OvernightIndexedSwap::new(terms).unwrap()
    };
    let not_constant = |swap: &OvernightIndexedSwap| {
        let err = swap.nominal().unwrap_err().to_string();
        assert!(err.contains("nominal is not constant"), "{err}");
    };

    // constant notional, same schedule
    let ois_1 = ois(vec![nominal], vec![nominal], annual.clone());
    assert_eq!(ois_1.fixed_schedule().tenor(), Some(years(1)));
    assert_eq!(ois_1.overnight_schedule().tenor(), Some(years(1)));
    assert_eq!(ois_1.payment_frequency().unwrap(), Frequency::Annual);
    assert_eq!(ois_1.nominal().unwrap(), nominal);
    assert_eq!(ois_1.nominals().unwrap(), [nominal]);
    assert_eq!(ois_1.fixed_nominals(), [nominal]);
    assert_eq!(ois_1.overnight_nominals(), [nominal]);

    // amortizing, same schedule
    let amortizing = vec![nominal, nominal / 2.0];
    let ois_2 = ois(amortizing.clone(), amortizing.clone(), annual.clone());
    assert_eq!(ois_2.payment_frequency().unwrap(), Frequency::Annual);
    not_constant(&ois_2);
    assert_eq!(ois_2.nominals().unwrap(), amortizing.as_slice());
    assert_eq!(ois_2.fixed_nominals(), amortizing.as_slice());
    assert_eq!(ois_2.overnight_nominals(), amortizing.as_slice());

    // constant notional, different schedules
    let ois_3 = ois(vec![nominal], vec![nominal], semiannual.clone());
    assert_eq!(ois_3.fixed_schedule().tenor(), Some(years(1)));
    assert_eq!(ois_3.overnight_schedule().tenor(), Some(months(6)));
    assert_eq!(ois_3.payment_frequency().unwrap(), Frequency::Semiannual);
    assert_eq!(ois_3.nominal().unwrap(), nominal);
    assert_eq!(ois_3.nominals().unwrap(), [nominal]);

    // amortizing, different schedules
    let overnight = vec![nominal, nominal, nominal / 2.0, nominal / 2.0];
    let ois_4 = ois(amortizing.clone(), overnight.clone(), semiannual);
    assert_eq!(ois_4.payment_frequency().unwrap(), Frequency::Semiannual);
    not_constant(&ois_4);
    let err = ois_4.nominals().unwrap_err().to_string();
    assert!(err.contains("different nominals"), "{err}");
    assert_eq!(ois_4.fixed_nominals(), amortizing.as_slice());
    assert_eq!(ois_4.overnight_nominals(), overnight.as_slice());
}

#[test]
fn test_make_ois_default_settlement_days() {
    let today = date(12, Month::May, 2025);
    let indices: Vec<(&str, Arc<OvernightIndex>)> = vec![
        ("SONIA", Arc::new(Sonia::new().into_overnight())),
        ("CORRA", Arc::new(Corra::new().into_overnight())),
        ("EONIA", Arc::new(Eonia::new().into_overnight())),
        ("ESTR", Arc::new(Estr::new().into_overnight())),
        ("FedFunds", Arc::new(FedFunds::new().into_overnight())),
        ("SOFR", Arc::new(Sofr::new().into_overnight())),
        ("AONIA", Arc::new(Aonia::new().into_overnight())),
        ("TONAR", Arc::new(Tonar::new().into_overnight())),
        ("SARON", Arc::new(Saron::new().into_overnight())),
        ("NZOCR", Arc::new(Nzocr::new().into_overnight())),
        ("DESTR", Arc::new(Destr::new().into_overnight())),
        ("SWESTR", Arc::new(Swestr::new().into_overnight())),
        ("KOFR", Arc::new(Kofr::new().into_overnight())),
    ];
    let start = |index: &Arc<OvernightIndex>, eval, days: Option<u32>| {
        let mut make = MakeOis::new(months(6), Arc::clone(index), eval).with_fixed_rate(0.01);
        if let Some(days) = days {
            make = make.with_settlement_days(days);
        }
        make.build().unwrap().start_date().unwrap()
    };
    for (name, index) in &indices {
        let lag = match *name {
            "SONIA" => 0,
            "CORRA" => 1,
            _ => 2,
        };
        assert_eq!(start(index, today, None), today + lag, "{name}");
        // overridden: 2 for CORRA, 1 otherwise
        let lag = if *name == "CORRA" { 2 } else { 1 };
        assert_eq!(
            start(index, today, Some(lag)),
            today + lag as i32,
            "{name} override"
        );
    }
    // from a Saturday, counted from the actual trade date
    let weekend = date(10, Month::May, 2025);
    assert_eq!(
        start(&indices[0].1, weekend, None),
        date(12, Month::May, 2025)
    );
    assert_eq!(
        start(&indices[1].1, weekend, None),
        date(12, Month::May, 2025)
    );
    assert_eq!(
        start(&indices[2].1, weekend, None),
        date(13, Month::May, 2025)
    );
}

#[test]
fn test_make_ois_end_of_month_regression_2453() {
    // before the fix the swap rolled backwards from 18 December 2028 and
    // had a front stub
    let today = date(16, Month::December, 2025);
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(today, 0.03, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let aonia = Arc::new(Aonia::with_forwarding(Some(curve)).into_overnight());
    let swap = MakeOis::new(years(3), aonia, today)
        .with_settlement_days(1)
        .with_end_of_month(true)
        .build()
        .unwrap();
    let dates = swap.overnight_schedule().dates();
    assert_eq!(dates[0], date(17, Month::December, 2025));
    assert_eq!(dates[1], date(17, Month::December, 2026));
}

#[test]
fn test_settlement_days_effective_date_conflict() {
    let today = date(5, Month::February, 2009);
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(today, 0.05, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let index = Arc::new(Estr::with_forwarding(Some(curve)).into_overnight());
    let effective_date = date(9, Month::February, 2009);
    let make = || MakeOis::new(years(5), Arc::clone(&index), today).with_fixed_rate(0.03);
    for builder in [
        make()
            .with_settlement_days(2)
            .with_effective_date(effective_date),
        make()
            .with_effective_date(effective_date)
            .with_settlement_days(2),
    ] {
        let err = builder.build().unwrap_err().to_string();
        assert!(err.contains("cannot set both"), "{err}");
    }
    make().with_settlement_days(2).build().unwrap();
    assert_eq!(
        make()
            .with_effective_date(effective_date)
            .build()
            .unwrap()
            .start_date()
            .unwrap(),
        effective_date
    );
    make().build().unwrap();
}

#[test]
fn test_rounding_precision() {
    let vars = CommonVars::new();
    let precision = 6;
    let fixed_rate = 0.03;
    let length = years(2);
    let swap = |rate, rounding| {
        vars.make_swap_full(
            length,
            rate,
            0.0,
            false,
            None,
            0,
            RateAveragingType::Compound,
            rounding,
        )
    };
    let plain = swap(fixed_rate, None);
    let rounded = swap(fixed_rate, Some(precision));
    assert_eq!(rounded.terms().rounding_precision, Some(precision));
    assert_eq!(plain.terms().rounding_precision, None);

    let round = Rounding::closest(precision);
    let mut any_rounding_applied = false;
    for (r, p) in rounded.overnight_leg().iter().zip(plain.overnight_leg()) {
        let (r, p) = (r.as_coupon().unwrap(), p.as_coupon().unwrap());
        let (rate_r, rate_p) = (r.rate(vars.today).unwrap(), p.rate(vars.today).unwrap());
        // the projected rate is not rounded...
        assert!((rate_r - rate_p).abs() <= 1.0e-15, "{rate_r} vs {rate_p}");
        // ...the amount is
        let amount = r.amount(vars.today).unwrap();
        let expected = r.nominal() * round.round(rate_r) * r.accrual_period();
        assert!(
            (amount - expected).abs() <= 1.0e-10,
            "{amount} vs {expected}"
        );
        if (amount - p.amount(vars.today).unwrap()).abs() > 0.0 {
            any_rounding_applied = true;
        }
    }
    assert!(
        any_rounding_applied,
        "rounding not propagated to the overnight leg"
    );

    // the leg NPV is the discounted rounded amounts
    let calculated = vars.price(&rounded).leg_npv(1).unwrap();
    let expected: Real = rounded
        .overnight_leg()
        .iter()
        .map(|cf| {
            cf.amount(vars.today).unwrap() * vars.estr_curve.discount(cf.date(), false).unwrap()
        })
        .sum();
    assert!(
        (calculated - expected).abs() <= 1.0e-10,
        "{calculated} vs {expected}"
    );

    // the par strike is solved on the rounded coupons
    let atm = MakeOis::new(length, Arc::clone(&vars.estr_index), vars.today)
        .with_effective_date(vars.settlement)
        .with_nominal(vars.nominal)
        .with_discounting_term_structure(Arc::clone(&vars.estr_curve))
        .with_rounding_precision(Some(precision))
        .build()
        .unwrap();
    let npv = vars.npv(&atm);
    assert!(npv.abs() <= 1.0e-10, "ATM swap with rounding: NPV {npv}");

    // the constructor rounds like MakeOis
    let mut terms = OvernightIndexedSwapTerms::new(
        SwapType::Payer,
        vars.nominal,
        rounded.fixed_schedule().clone(),
        fixed_rate,
        DayCounter::new(Actual360::new()),
        Arc::clone(&vars.estr_index),
    );
    terms.overnight_schedule = rounded.overnight_schedule().clone();
    terms.rounding_precision = Some(precision);
    let by_constructor = OvernightIndexedSwap::new(terms).unwrap();
    for (a, b) in by_constructor
        .overnight_leg()
        .iter()
        .zip(rounded.overnight_leg())
    {
        assert_eq!(a.amount(vars.today).unwrap(), b.amount(vars.today).unwrap());
    }
}

#[test]
fn test_spot_date_from_non_business_evaluation_date() {
    // a Saturday: settlement days count from it
    let today = date(20, Month::June, 2026);
    let index = Arc::new(Estr::new().into_overnight());
    let expected = index
        .fixing_calendar()
        .advance(
            today,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let swap = MakeOis::new(years(1), index, today)
        .with_fixed_rate(0.03)
        .with_settlement_days(2)
        .build()
        .unwrap();
    assert_eq!(swap.start_date().unwrap(), expected);
}

#[test]
fn test_settlement_calendar() {
    // 3 July 2026 is a TARGET business day but a US holiday
    let today = date(2, Month::July, 2026);
    let index = Arc::new(Estr::new().into_overnight());
    let settlement_calendar = Calendar::new(JointCalendar::new(
        vec![
            Calendar::new(Target::new()),
            Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
        ],
        JointCalendarRule::JoinHolidays,
    ));
    let two_days = |calendar: &Calendar| {
        calendar
            .advance(
                today,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    };
    let expected = two_days(&settlement_calendar);
    let swap = MakeOis::new(years(1), Arc::clone(&index), today)
        .with_fixed_rate(0.03)
        .with_settlement_days(2)
        .with_settlement_calendar(settlement_calendar)
        .build()
        .unwrap();
    assert_eq!(swap.start_date().unwrap(), expected);
    assert_ne!(expected, two_days(&index.fixing_calendar()));
}

// ---------------------------------------------------------------------------
// Bootstrap cases (production `DepositRateHelper` / `OisRateHelper`).

type Helper = Arc<dyn BootstrapHelper<dyn YieldTermStructure>>;

/// C++ `Datum`: settlement days, tenor, rate in percent.
type Datum = (u32, i32, TimeUnit, Rate);

const DEPOSIT_DATA: [Datum; 2] = [
    // only the one-day deposits of the C++ table make it into the curve
    (0, 1, TimeUnit::Days, 1.10),
    (1, 1, TimeUnit::Days, 1.10),
];

const ESTR_SWAP_DATA: [Datum; 33] = [
    (2, 1, TimeUnit::Weeks, 1.245),
    (2, 2, TimeUnit::Weeks, 1.269),
    (2, 3, TimeUnit::Weeks, 1.277),
    (2, 1, TimeUnit::Months, 1.281),
    (2, 2, TimeUnit::Months, 1.18),
    (2, 3, TimeUnit::Months, 1.143),
    (2, 4, TimeUnit::Months, 1.125),
    (2, 5, TimeUnit::Months, 1.116),
    (2, 6, TimeUnit::Months, 1.111),
    (2, 7, TimeUnit::Months, 1.109),
    (2, 8, TimeUnit::Months, 1.111),
    (2, 9, TimeUnit::Months, 1.117),
    (2, 10, TimeUnit::Months, 1.129),
    (2, 11, TimeUnit::Months, 1.141),
    (2, 12, TimeUnit::Months, 1.153),
    (2, 15, TimeUnit::Months, 1.218),
    (2, 18, TimeUnit::Months, 1.308),
    (2, 21, TimeUnit::Months, 1.407),
    (2, 2, TimeUnit::Years, 1.510),
    (2, 3, TimeUnit::Years, 1.916),
    (2, 4, TimeUnit::Years, 2.254),
    (2, 5, TimeUnit::Years, 2.523),
    (2, 6, TimeUnit::Years, 2.746),
    (2, 7, TimeUnit::Years, 2.934),
    (2, 8, TimeUnit::Years, 3.092),
    (2, 9, TimeUnit::Years, 3.231),
    (2, 10, TimeUnit::Years, 3.380),
    (2, 11, TimeUnit::Years, 3.457),
    (2, 12, TimeUnit::Years, 3.544),
    (2, 15, TimeUnit::Years, 3.702),
    (2, 20, TimeUnit::Years, 3.703),
    (2, 25, TimeUnit::Years, 3.541),
    (2, 30, TimeUnit::Years, 3.369),
];

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

/// One OIS helper per row of `ESTR_SWAP_DATA` on ESTR, from `today`.
fn estr_helpers(
    today: Date,
    terms: impl Fn(Period) -> OisRateHelperTerms,
) -> rustingale_core::Result<Vec<Helper>> {
    let estr = Arc::new(Estr::new().into_overnight());
    ESTR_SWAP_DATA
        .iter()
        .map(
            |&(days, n, unit, rate)| -> rustingale_core::Result<Helper> {
                let mut t = terms(Period::new(n, unit));
                if let OisSchedule::Tenor {
                    settlement_days, ..
                } = &mut t.schedule
                {
                    *settlement_days = Some(days);
                }
                Ok(Arc::new(OisRateHelper::new(
                    quote(0.01 * rate),
                    Arc::clone(&estr),
                    t,
                    today,
                )?))
            },
        )
        .collect()
}

/// Asserts each quoted swap reprices to its quote within `tolerance`.
fn check_curve_consistency(
    vars: &CommonVars,
    tolerance: Real,
    make: impl Fn(Period) -> OvernightIndexedSwap,
) {
    for &(_, n, unit, rate) in &ESTR_SWAP_DATA {
        let term = Period::new(n, unit);
        let expected = rate / 100.0;
        let calculated = vars.fair_rate(&make(term));
        let error = (expected - calculated).abs();
        assert!(
            error <= tolerance,
            "{term}: quoted {expected}, calculated {calculated}, error {error}"
        );
    }
}

/// C++ `testBootstrap`.
fn test_bootstrap(telescopic: bool, averaging: RateAveragingType, tolerance: Real) {
    let today = CommonVars::new().today;
    let payment_lag = 2;
    let euribor3m = Euribor3M::new();
    let mut helpers: Vec<Helper> = DEPOSIT_DATA
        .iter()
        .map(|&(days, n, unit, rate)| -> Helper {
            Arc::new(
                DepositRateHelper::new(
                    quote(0.01 * rate),
                    Period::new(n, unit),
                    days,
                    euribor3m.fixing_calendar(),
                    euribor3m.business_day_convention(),
                    euribor3m.end_of_month(),
                    euribor3m.day_counter().clone(),
                    today,
                )
                .unwrap(),
            )
        })
        .collect();
    helpers.extend(
        estr_helpers(today, |tenor| {
            let mut t = OisRateHelperTerms::tenor(None, tenor);
            t.telescopic_value_dates = telescopic;
            t.payment_lag = payment_lag;
            t.overnight_spread = Some(quote(0.0));
            t.averaging_method = averaging;
            t
        })
        .unwrap(),
    );
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::new(
            today,
            helpers,
            a365(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap(),
    );
    let vars = CommonVars::with_curve(|_, _| Arc::clone(&curve));
    // the bootstrap's telescopic value dates against the swaps' plain ones
    check_curve_consistency(&vars, tolerance, |term| {
        vars.make_swap_full(term, 0.0, 0.0, false, None, payment_lag, averaging, None)
    });
}

#[test]
fn test_base_bootstrap() {
    test_bootstrap(false, RateAveragingType::Compound, 1.0e-8);
}

#[test]
fn test_bootstrap_with_arithmetic_average() {
    test_bootstrap(false, RateAveragingType::Simple, 1.0e-8);
}

#[test]
fn test_bootstrap_with_telescopic_dates() {
    test_bootstrap(true, RateAveragingType::Compound, 1.0e-8);
}

#[test]
fn test_bootstrap_with_telescopic_dates_and_arithmetic_average() {
    // the approximation omits the convexity correction
    test_bootstrap(true, RateAveragingType::Simple, 1.0e-5);
}

#[test]
fn test_bootstrap_with_custom_pricer() {
    let today = CommonVars::new().today;
    let payment_lag = 2;
    let averaging = RateAveragingType::Simple;
    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(
        ArithmeticAveragedOvernightIndexedCouponPricer::with_params(0.02, 0.15, true, None, false),
    );
    let helpers = estr_helpers(today, |tenor| {
        let mut t = OisRateHelperTerms::tenor(None, tenor);
        t.payment_lag = payment_lag;
        t.overnight_spread = Some(quote(0.0));
        t.averaging_method = averaging;
        t.pricer = Some(Arc::clone(&pricer));
        t
    })
    .unwrap();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::new(
            today,
            helpers,
            a365(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap(),
    );
    let vars = CommonVars::with_curve(|_, _| Arc::clone(&curve));
    check_curve_consistency(&vars, 1.0e-8, |term| {
        let swap = vars.make_swap_full(term, 0.0, 0.0, false, None, payment_lag, averaging, None);
        set_coupon_pricer(swap.overnight_leg(), Arc::clone(&pricer)).unwrap();
        swap
    });
}

/// C++ `testBootstrapWithLookback`.
fn test_bootstrap_with_lookback(
    lookback_days: Natural,
    lockout_days: Natural,
    apply_observation_shift: bool,
    telescopic: bool,
    payment_lag: Integer,
) -> rustingale_core::Result<()> {
    let today = CommonVars::new().today;
    let helpers = estr_helpers(today, |tenor| {
        let mut t = OisRateHelperTerms::tenor(None, tenor);
        t.telescopic_value_dates = telescopic;
        t.payment_lag = payment_lag;
        t.overnight_spread = Some(quote(0.0));
        t.lookback_days = Some(lookback_days);
        t.lockout_days = lockout_days;
        t.apply_observation_shift = apply_observation_shift;
        t
    })?;
    let curve: Arc<dyn YieldTermStructure> = Arc::new(PiecewiseYieldCurve::new(
        today,
        helpers,
        a365(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
    )?);
    let vars = CommonVars::with_curve(|_, _| Arc::clone(&curve));
    check_curve_consistency(&vars, 1.0e-8, |term| {
        MakeOis::new(term, Arc::clone(&vars.estr_index), vars.today)
            .with_fixed_rate(0.0)
            .with_effective_date(vars.settlement)
            .with_nominal(vars.nominal)
            .with_payment_lag(payment_lag)
            .with_discounting_term_structure(Arc::clone(&vars.estr_curve))
            .with_lookback_days(lookback_days)
            .with_lockout_days(lockout_days)
            .with_observation_shift(apply_observation_shift)
            .with_telescopic_value_dates(telescopic)
            .build()
            .unwrap()
    });
    Ok(())
}

fn assert_telescopic_refused(result: rustingale_core::Result<()>) {
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("Telescopic formula cannot be applied"),
        "{err}"
    );
}

#[test]
fn test_bootstrap_with_lookback_days() {
    test_bootstrap_with_lookback(2, 0, false, false, 2).unwrap();
    assert_telescopic_refused(test_bootstrap_with_lookback(2, 0, false, true, 2));
}

#[test]
fn test_bootstrap_with_lookback_days_and_shift() {
    test_bootstrap_with_lookback(2, 0, true, false, 2).unwrap();
    test_bootstrap_with_lookback(2, 0, true, true, 2).unwrap();
}

#[test]
fn test_bootstrap_with_lockout_days() {
    test_bootstrap_with_lookback(2, 2, false, false, 0).unwrap();
    assert_telescopic_refused(test_bootstrap_with_lookback(2, 2, false, true, 0));
}

#[test]
fn test_bootstrap_with_lockout_days_and_shift() {
    test_bootstrap_with_lookback(2, 2, true, false, 0).unwrap();
    test_bootstrap_with_lookback(2, 2, true, true, 0).unwrap();
}

#[test]
fn test_bootstrap_regression() {
    let data: [Datum; 23] = [
        (0, 1, TimeUnit::Days, 0.0066),
        (2, 1, TimeUnit::Weeks, 0.006_445),
        (2, 2, TimeUnit::Weeks, 0.006_455),
        (2, 3, TimeUnit::Weeks, 0.006_45),
        (2, 1, TimeUnit::Months, 0.006_75),
        (2, 2, TimeUnit::Months, 0.007),
        (2, 3, TimeUnit::Months, 0.007_24),
        (2, 4, TimeUnit::Months, 0.007_533),
        (2, 5, TimeUnit::Months, 0.007_85),
        (2, 6, TimeUnit::Months, 0.008_14),
        (2, 9, TimeUnit::Months, 0.008_89),
        (2, 1, TimeUnit::Years, 0.009_67),
        (2, 2, TimeUnit::Years, 0.012_21),
        (2, 3, TimeUnit::Years, 0.014_13),
        (2, 4, TimeUnit::Years, 0.015_55),
        (2, 5, TimeUnit::Years, 0.016_72),
        (2, 10, TimeUnit::Years, 0.020_05),
        (2, 12, TimeUnit::Years, 0.0208),
        (2, 15, TimeUnit::Years, 0.021_52),
        (2, 20, TimeUnit::Years, 0.022_15),
        (2, 25, TimeUnit::Years, 0.022_33),
        (2, 30, TimeUnit::Years, 0.022_34),
        (2, 40, TimeUnit::Years, 0.022_33),
    ];
    let today = date(21, Month::February, 2017);
    let index = Arc::new(FedFunds::new().into_overnight());
    let (_, n, unit, rate) = data[0];
    let mut helpers: Vec<Helper> = vec![Arc::new(
        DepositRateHelper::new(
            quote(rate),
            Period::new(n, unit),
            index.fixing_days(),
            index.fixing_calendar(),
            index.business_day_convention(),
            index.end_of_month(),
            index.day_counter().clone(),
            today,
        )
        .unwrap(),
    )];
    for &(days, n, unit, rate) in &data[1..] {
        let mut t = OisRateHelperTerms::tenor(Some(days), Period::new(n, unit));
        t.payment_lag = 2;
        // this bootstrap fails with the default LastRelevantDate choice
        t.pillar = PillarChoice::MaturityDate;
        helpers.push(Arc::new(
            OisRateHelper::new(quote(rate), Arc::clone(&index), t, today).unwrap(),
        ));
    }
    let curve = PiecewiseYieldCurve::from_settlement_days(
        today,
        0,
        Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond)),
        helpers,
        a365(),
        Vec::new(),
        Vec::new(),
        LogCubic::monotonic(),
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::default(),
    )
    .unwrap();
    curve.discount_time(1.0, false).unwrap();
}

#[test]
fn test_131_bootstrap_regression() {
    let today = date(11, Month::December, 2012);
    let estr = Arc::new(Estr::new().into_overnight());
    let helpers: Vec<Helper> = vec![
        Arc::new(
            OisRateHelper::new(
                quote(0.070 / 100.0),
                Arc::clone(&estr),
                OisRateHelperTerms::tenor(Some(2), Period::new(1, TimeUnit::Weeks)),
                today,
            )
            .unwrap(),
        ),
        Arc::new(
            OisRateHelper::new(
                quote(0.046 / 100.0),
                Arc::clone(&estr),
                OisRateHelperTerms::dates(
                    date(16, Month::January, 2013),
                    date(13, Month::February, 2013),
                ),
                today,
            )
            .unwrap(),
        ),
    ];
    let curve = PiecewiseYieldCurve::from_settlement_days(
        today,
        0,
        Calendar::new(Target::new()),
        helpers,
        a365(),
        Vec::new(),
        Vec::new(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
        YieldBootstrapSolver::default(),
    )
    .unwrap();
    // the reference node plus one per helper
    assert_eq!(curve.nodes().len(), 3);
}

#[test]
fn test_bootstrap_with_different_calendars() {
    let today = date(10, Month::April, 2025);
    let data: [Datum; 3] = [
        (2, 1, TimeUnit::Years, 0.037_755),
        (2, 2, TimeUnit::Years, 0.034_115),
        (2, 3, TimeUnit::Years, 0.033_417),
    ];
    let index = Arc::new(Sofr::new().into_overnight());
    let calendar = Calendar::new(UnitedStates::new(UnitedStatesMarket::FederalReserve));
    let helpers: Vec<OisRateHelper> = data
        .iter()
        .map(|&(days, n, unit, rate)| {
            let mut t = OisRateHelperTerms::tenor(Some(days), Period::new(n, unit));
            t.payment_calendar = Some(calendar.clone());
            t.fixed_calendar = Some(calendar.clone());
            t.overnight_calendar = Some(calendar.clone());
            OisRateHelper::new(quote(rate), Arc::clone(&index), t, today).unwrap()
        })
        .collect();
    let last = helpers.last().unwrap();
    // Good Friday: a SOFR holiday but not a Federal Reserve one
    assert_eq!(last.maturity_date(), date(14, Month::April, 2028));
    // end of the last fixing
    assert_eq!(last.latest_relevant_date(), date(17, Month::April, 2028));
    let helpers: Vec<Helper> = helpers.into_iter().map(|h| Arc::new(h) as Helper).collect();
    let curve = PiecewiseYieldCurve::new(
        today,
        helpers,
        a365(),
        BackwardFlat,
        YieldBootstrapTrait::ForwardRate,
    )
    .unwrap();
    assert_eq!(curve.nodes().len(), 4);
}

#[test]
fn test_nonstandard_swap_conversion_preserves_observation_conventions() {
    let today = date(30, Month::June, 2025);
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.03, DayCounter::new(Actual360::new())).unwrap());
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))).into_overnight());
    let calendar = sofr.fixing_calendar();
    let advance = |d: Date, n: i32| {
        calendar
            .advance(
                d,
                n,
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    };
    let start = advance(today, 1);
    let end = advance(start, 2);
    let schedule = Schedule::new(
        start,
        end,
        months(6),
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap();
    let terms = |telescopic: bool, averaging: RateAveragingType| {
        let mut terms = OvernightIndexedSwapTerms::new(
            SwapType::Payer,
            1.0,
            schedule.clone(),
            0.03,
            DayCounter::new(Actual360::new()),
            Arc::clone(&sofr),
        );
        terms.payment_lag = 2;
        terms.payment_adjustment = BusinessDayConvention::Following;
        terms.payment_calendar = Some(calendar.clone());
        terms.telescopic_value_dates = telescopic;
        terms.averaging_method = averaging;
        terms.evaluation_date = Some(today);
        terms
    };
    let mut source_terms = terms(true, RateAveragingType::Compound);
    source_terms.lookback_days = Some(5);
    source_terms.lockout_days = 2;
    source_terms.apply_observation_shift = true;
    let source = OvernightIndexedSwap::new(source_terms).unwrap();
    let converted = NonstandardSwap::from_overnight_indexed(&source).unwrap();
    let source_coupon = coupon(&source.overnight_leg()[0]);
    let converted_coupon = coupon(&converted.floating_leg()[0]);
    assert_eq!(converted_coupon.fixing_days(), source_coupon.fixing_days());
    assert_eq!(
        converted_coupon.lockout_days(),
        source_coupon.lockout_days()
    );
    assert_eq!(
        converted_coupon.apply_observation_shift(),
        source_coupon.apply_observation_shift()
    );
    assert_eq!(converted_coupon.value_dates(), source_coupon.value_dates());
    assert_eq!(
        converted_coupon.fixing_dates(),
        source_coupon.fixing_dates()
    );

    let simple_source = OvernightIndexedSwap::new(terms(false, RateAveragingType::Simple)).unwrap();
    let simple_converted = NonstandardSwap::from_overnight_indexed(&simple_source).unwrap();
    assert_eq!(
        coupon(&simple_converted.floating_leg()[0]).averaging_method(),
        RateAveragingType::Simple
    );

    let engine = DiscountingSwapEngine::new(Arc::clone(&curve), today);
    let npv = |r: SwapResults| r.value;
    let diff = npv(engine.calculate(&converted).unwrap()) - npv(engine.calculate(&source).unwrap());
    assert!(diff.abs() < 1.0e-12, "{diff}");
    let diff = npv(engine.calculate(&simple_converted).unwrap())
        - npv(engine.calculate(&simple_source).unwrap());
    assert!(diff.abs() < 1.0e-12, "{diff}");
}

// ---------------------------------------------------------------------------
// Rust-only checks of conventions the C++ cases leave untested.

fn coupon(cf: &Arc<dyn CashFlow>) -> &OvernightIndexedCoupon {
    cf.as_any()
        .downcast_ref::<OvernightIndexedCoupon>()
        .unwrap()
}

#[test]
fn test_payment_lag_and_lockout_reach_the_overnight_leg() {
    let vars = CommonVars::new();
    let swap = MakeOis::new(years(2), Arc::clone(&vars.estr_index), vars.today)
        .with_fixed_rate(0.03)
        .with_payment_lag(2)
        .with_lockout_days(2)
        .build()
        .unwrap();
    for cf in swap.overnight_leg() {
        let c = coupon(cf);
        let end = c.accrual_end_date();
        let expected = vars
            .calendar
            .advance(
                end,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        assert_eq!(cf.date(), expected, "payment lag");
        // the last two fixings repeat the one before the lockout
        let fixings = c.fixing_dates();
        let n = fixings.len();
        assert_eq!(fixings[n - 1], fixings[n - 3], "lockout");
        assert_eq!(fixings[n - 2], fixings[n - 3], "lockout");
    }
}

#[test]
fn test_rounding_precision_range() {
    let vars = CommonVars::new();
    for precision in [-1, 17] {
        let result = MakeOis::new(years(1), Arc::clone(&vars.estr_index), vars.today)
            .with_fixed_rate(0.03)
            .with_rounding_precision(Some(precision))
            .build();
        let err = result.unwrap_err().to_string();
        assert!(err.contains("must be between 0 and 16"), "{err}");
    }
    for precision in [0, 16] {
        MakeOis::new(years(1), Arc::clone(&vars.estr_index), vars.today)
            .with_fixed_rate(0.03)
            .with_rounding_precision(Some(precision))
            .build()
            .unwrap();
    }
}

#[test]
fn test_make_ois_forward_start() {
    let vars = CommonVars::new();
    let start = |forward: Period| {
        MakeOis::new(years(1), Arc::clone(&vars.estr_index), vars.today)
            .with_fixed_rate(0.03)
            .with_forward_start(forward)
            .build()
            .unwrap()
            .start_date()
            .unwrap()
    };
    let spot = vars.settlement; // Monday 9 February 2009
    // a Saturday rolls forward...
    assert_eq!(start(Period::new(5, TimeUnit::Days)), spot + 7);
    // ...or, for a negative forward start, back
    assert_eq!(start(Period::new(-2, TimeUnit::Days)), spot - 3);
}

#[test]
fn test_make_ois_zero_rule_pays_once() {
    let vars = CommonVars::new();
    let swap = MakeOis::new(years(3), Arc::clone(&vars.estr_index), vars.today)
        .with_fixed_rate(0.03)
        .with_fixed_leg_rule(DateGenerationRule::Zero)
        .build()
        .unwrap();
    assert_eq!(swap.fixed_schedule().dates().len(), 2);
    assert_eq!(swap.fixed_leg().len(), 1);
    assert_eq!(swap.overnight_leg().len(), 3);
}

#[test]
fn test_make_ois_default_end_of_month() {
    let vars = CommonVars::new();
    // Friday 28 February 2025 ends its month: by default the schedule
    // rolls on month ends
    let schedule = |eom: Option<bool>| {
        let mut make = MakeOis::new(years(1), Arc::clone(&vars.estr_index), vars.today)
            .with_fixed_rate(0.03)
            .with_effective_date(date(28, Month::February, 2025))
            .with_payment_frequency(Frequency::Semiannual);
        if let Some(eom) = eom {
            make = make.with_end_of_month(eom);
        }
        make.build().unwrap().overnight_schedule().dates()[1]
    };
    assert_eq!(schedule(None), date(29, Month::August, 2025));
    assert_eq!(schedule(Some(true)), date(29, Month::August, 2025));
    assert_eq!(schedule(Some(false)), date(28, Month::August, 2025));
}

#[test]
fn test_deposit_rate_helper_dates_and_forecast() {
    let vars = CommonVars::new(); // Thursday 5 February 2009, flat 5% continuous
    let euribor3m = Euribor3M::new();
    let deposit = |tenor: Period, days| {
        DepositRateHelper::new(
            quote(0.0),
            tenor,
            days,
            euribor3m.fixing_calendar(),
            euribor3m.business_day_convention(),
            euribor3m.end_of_month(),
            euribor3m.day_counter().clone(),
            vars.today,
        )
        .unwrap()
    };
    let on = deposit(Period::new(1, TimeUnit::Days), 0);
    assert_eq!(on.earliest_date(), vars.today);
    assert_eq!(on.maturity_date(), date(6, Month::February, 2009));
    let three_months = deposit(months(3), 2);
    assert_eq!(three_months.earliest_date(), date(9, Month::February, 2009));
    // 9 May is a Saturday
    assert_eq!(three_months.maturity_date(), date(11, Month::May, 2009));
    assert_eq!(three_months.pillar_date(), date(11, Month::May, 2009));
    // simple Actual/360 rate over 91 days of a 5% continuous Actual/365 curve
    let expected = ((0.05 * 91.0 / 365.0_f64).exp() - 1.0) / (91.0 / 360.0);
    let implied = three_months.implied_quote(&*vars.estr_curve).unwrap();
    assert!(
        (implied - expected).abs() < 1.0e-14,
        "{implied} vs {expected}"
    );
}

#[test]
fn test_ois_rate_helper_dates() {
    let vars = CommonVars::new();
    let helper = |terms: OisRateHelperTerms| {
        OisRateHelper::new(quote(0.0), Arc::clone(&vars.estr_index), terms, vars.today).unwrap()
    };
    // settlement days reach the spot date
    let spot_today = helper(OisRateHelperTerms::tenor(Some(0), years(1)));
    assert_eq!(spot_today.earliest_date(), vars.today);
    // explicit dates
    let start = date(12, Month::February, 2009);
    let end = date(12, Month::March, 2009);
    let dated = helper(OisRateHelperTerms::dates(start, end));
    assert_eq!(dated.earliest_date(), start);
    assert_eq!(dated.maturity_date(), end);
    // the payment calendar: a lag of two days after Thursday 12 March is
    // Saturday on a null calendar, Monday on TARGET
    let mut terms = OisRateHelperTerms::dates(start, end);
    terms.payment_lag = 2;
    terms.payment_calendar = Some(Calendar::new(NullCalendar::new()));
    let null_paid = helper(terms);
    assert_eq!(
        null_paid.swap().overnight_leg()[0].date(),
        date(14, Month::March, 2009)
    );
    let mut terms = OisRateHelperTerms::dates(start, end);
    terms.payment_lag = 2;
    let target_paid = helper(terms);
    assert_eq!(
        target_paid.swap().overnight_leg()[0].date(),
        date(16, Month::March, 2009)
    );
}

#[test]
fn test_ois_rate_helper_spread_and_exogenous_discounting() {
    let vars = CommonVars::new(); // ESTR forecast curve: flat 5%
    let discount: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(vars.today, 0.03, a365()).unwrap());
    let spread = 0.001;
    let mut terms = OisRateHelperTerms::tenor(Some(2), years(5));
    terms.overnight_spread = Some(quote(spread));
    terms.discount_curve = Some(Arc::clone(&discount));
    // legs paying at different frequencies, so that discounting matters
    terms.fixed_payment_frequency = Some(Frequency::Quarterly);
    let helper = OisRateHelper::new(
        quote(0.0),
        Arc::new(Estr::new().into_overnight()),
        terms,
        vars.today,
    )
    .unwrap();
    let implied = helper.implied_quote(&*vars.estr_curve).unwrap();
    // the fair rate of the same swap with the spread, discounted apart
    let swap = MakeOis::new(years(5), Arc::clone(&vars.estr_index), vars.today)
        .with_settlement_days(2)
        .with_fixed_rate(0.0)
        .with_overnight_leg_spread(spread)
        .with_fixed_leg_payment_frequency(Frequency::Quarterly)
        .build()
        .unwrap();
    let results = DiscountingSwapEngine::new(discount, vars.today)
        .calculate(&swap)
        .unwrap();
    let expected = swap.fair_rate(&results).unwrap();
    assert!(
        (implied - expected).abs() < 1.0e-12,
        "{implied} vs {expected}"
    );
    // and discounting on the forecast curve gives a different rate
    assert!((implied - vars.fair_rate(&swap)).abs() > 1.0e-6);
}
