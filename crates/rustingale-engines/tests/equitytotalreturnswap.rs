//! Port of QuantLib `test-suite/equitytotalreturnswap.cpp`.

use std::sync::Arc;

use rustingale_cashflows::CashFlow;
use rustingale_core::{Real, SimpleQuote};
use rustingale_currencies::USDCurrency;
use rustingale_engines::DiscountingSwapEngine;
use rustingale_indexes::{EquityIndex, FixingHistory, Index, Sofr, USDLibor};
use rustingale_instruments::{
    EquityTotalReturnSwap, Instrument, PricingEngine, SwapResults, SwapType,
    TotalReturnInterestIndex,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, MakeSchedule, Month, Period, Schedule,
    TimeUnit,
};

use SwapType::{Payer, Receiver};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

/// C++'s `CommonVars`: the indexes with their fixings and the flat curves,
/// on 27 January 2023.
struct CommonVars {
    today: Date,
    calendar: Calendar,
    day_count: DayCounter,
    equity_index: Arc<EquityIndex>,
    usd_libor: TotalReturnInterestIndex,
    sofr: TotalReturnInterestIndex,
    interest: Arc<dyn YieldTermStructure>,
    engine: DiscountingSwapEngine,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
        let day_count = DayCounter::new(Actual365Fixed::new());
        let today = calendar.adjust(
            date(27, Month::January, 2023),
            BusinessDayConvention::Following,
        );
        let interest: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(today, 0.0375, day_count.clone()).unwrap());
        let dividend: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(today, 0.005, day_count.clone()).unwrap());

        let equity_index = EquityIndex::with_curves(
            "eqIndex",
            calendar.clone(),
            USDCurrency::new(),
            Some(Arc::clone(&interest)),
            Some(dividend),
            Some(Arc::new(SimpleQuote::new(8700.0))),
        )
        .with_fixing_history(FixingHistory::new());
        equity_index
            .add_fixing(date(5, Month::January, 2023), 9010.0, false)
            .unwrap();
        equity_index.add_fixing(today, 8690.0, false).unwrap();

        let sofr = Sofr::with_forwarding(Some(Arc::clone(&interest)))
            .with_fixing_history(FixingHistory::new())
            .into_overnight();
        let sofr_fixings = [
            (3, 0.03),
            (4, 0.031),
            (5, 0.031),
            (6, 0.031),
            (9, 0.032),
            (10, 0.033),
            (11, 0.033),
            (12, 0.033),
            (13, 0.033),
            (17, 0.033),
            (18, 0.034),
            (19, 0.034),
            (20, 0.034),
            (23, 0.034),
            (24, 0.034),
            (25, 0.034),
            (26, 0.034),
        ];
        for (day, fixing) in sofr_fixings {
            sofr.add_fixing(date(day, Month::January, 2023), fixing, false)
                .unwrap();
        }

        let usd_libor = USDLibor::with_forwarding(
            Period::new(3, TimeUnit::Months),
            Some(Arc::clone(&interest)),
        )
        .unwrap()
        .with_fixing_history(FixingHistory::new())
        .into_ibor();
        usd_libor
            .add_fixing(date(3, Month::January, 2023), 0.035, false)
            .unwrap();

        Self {
            today,
            calendar,
            day_count,
            equity_index: Arc::new(equity_index),
            usd_libor: TotalReturnInterestIndex::Ibor(Arc::new(usd_libor)),
            sofr: TotalReturnInterestIndex::Overnight(Arc::new(sofr)),
            engine: DiscountingSwapEngine::new(Arc::clone(&interest), today),
            interest,
        }
    }

    fn schedule(&self, start: Date, end: Date) -> Schedule {
        MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(Period::new(3, TimeUnit::Months))
            .with_calendar(self.calendar.clone())
            .with_convention(BusinessDayConvention::Following)
            .backwards()
            .build()
            .unwrap()
    }

    fn create_trs(
        &self,
        case: &Case,
        nominal: Real,
    ) -> rustingale_core::Result<EquityTotalReturnSwap> {
        let schedule = self.schedule(case.start, case.end);
        let index = if case.overnight {
            &self.sofr
        } else {
            &self.usd_libor
        };
        EquityTotalReturnSwap::builder(
            case.swap_type,
            nominal,
            schedule.clone(),
            Arc::clone(&self.equity_index),
            index.clone(),
            self.day_count.clone(),
            case.margin,
        )
        .with_gearing(case.gearing)
        .with_payment_calendar(schedule.calendar().clone())
        .with_payment_convention(BusinessDayConvention::Following)
        .with_payment_delay(case.payment_delay)
        .build()
    }

    fn price(&self, trs: &EquityTotalReturnSwap) -> SwapResults {
        self.engine.calculate(trs).unwrap()
    }
}

/// The arguments of C++'s `checkFairMarginCalculation` and
/// `checkNPVCalculation`.
struct Case {
    swap_type: SwapType,
    start: Date,
    end: Date,
    overnight: bool,
    margin: Real,
    gearing: Real,
    payment_delay: u32,
}

/// The cases of `testFairMargin` and `testTRSNPV`, with QuantLib's NPV,
/// equity leg, interest leg and fair margin.
fn cases() -> Vec<(Case, [Real; 4])> {
    let jan5 = date(5, Month::January, 2023);
    let apr5 = date(5, Month::April, 2023);
    let jan31 = date(31, Month::January, 2023);
    let apr30 = date(30, Month::April, 2023);
    let case = |swap_type, start, end, overnight, margin, gearing, payment_delay| Case {
        swap_type,
        start,
        end,
        overnight,
        margin,
        gearing,
        payment_delay,
    };
    vec![
        (
            case(Receiver, jan5, apr5, false, 0.0, 1.0, 0),
            [
                -369133.54216597136,
                -283432.99846136727,
                -85700.543704604104,
                -0.15075369907034689,
            ],
        ),
        (
            case(Payer, jan5, apr5, false, 0.01, 1.0, 0),
            [
                393619.41179585824,
                283432.99846136727,
                110186.41333449098,
                -0.15075369907034689,
            ],
        ),
        (
            case(Payer, jan5, apr5, false, 0.0, 0.0, 0),
            [
                283432.99846136727,
                283432.99846136727,
                0.0,
                -0.11575369907034688,
            ],
        ),
        (
            case(Receiver, jan31, apr30, false, -0.005, 1.0, 2),
            [
                1149.5599251797976,
                79669.275572521685,
                -78519.715647341887,
                -0.0045291685952117584,
            ],
        ),
        (
            case(Receiver, jan5, apr5, true, 0.0, 1.0, 0),
            [
                -372007.42902583414,
                -283432.99846136727,
                -88574.430564466864,
                -0.15192739104179925,
            ],
        ),
        (
            case(Payer, jan5, apr5, true, 0.01, 1.0, 0),
            [
                396493.29865572101,
                283432.99846136727,
                113060.30019435375,
                -0.15192739104179925,
            ],
        ),
        (
            case(Receiver, jan31, apr30, true, -0.005, 1.0, 2),
            [
                1154.2276858201949,
                79669.275572521685,
                -78515.04788670149,
                -0.0045272567955296408,
            ],
        ),
    ]
}

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tolerance:e}"
    );
}

/// Relative tolerance against QuantLib's values.
const QUANTLIB_TOLERANCE: Real = 1e-12;

fn assert_quantlib(what: &str, calculated: Real, quantlib: Real) {
    assert_close(
        what,
        calculated,
        quantlib,
        QUANTLIB_TOLERANCE * quantlib.abs().max(1.0),
    );
}

/// C++ `testFairMargin`: a swap at the fair margin is worth zero, on Libor
/// and on SOFR; the fair margins match QuantLib's.
#[test]
fn test_fair_margin() {
    let vars = CommonVars::new();
    let nominal = 1.0e7;
    for (case, quantlib) in cases() {
        let trs = vars.create_trs(&case, nominal).unwrap();
        let name = trs.interest_rate_index().name();
        let fair_margin = trs.fair_margin(&vars.price(&trs)).unwrap();
        let par = vars
            .create_trs(
                &Case {
                    margin: fair_margin,
                    ..case
                },
                nominal,
            )
            .unwrap();
        let npv = vars.price(&par).value;
        assert!(
            npv.abs() <= 1.0e-8,
            "{name}: NPV {npv} at the fair margin {fair_margin}"
        );
        assert_quantlib(&format!("{name}: fair margin"), fair_margin, quantlib[3]);
    }
}

/// C++ `testErrorWhenNegativeNominal`.
#[test]
fn test_error_when_negative_nominal() {
    let vars = CommonVars::new();
    let case = cases().swap_remove(0).0;
    let error = vars.create_trs(&case, -1.0e7).unwrap_err().to_string();
    assert!(error.contains("Nominal cannot be negative"), "{error}");
}

/// The leg's value: each flow's amount discounted from its date (C++'s
/// `legNPV`).
fn leg_npv(leg: &[Arc<dyn CashFlow>], curve: &dyn YieldTermStructure, today: Date) -> Real {
    leg.iter()
        .map(|cf| cf.amount(today).unwrap() * curve.discount(cf.date(), false).unwrap())
        .sum()
}

/// C++ `testEquityLegNPV`: the equity leg is the index's return over the
/// schedule, discounted.
#[test]
fn test_equity_leg_npv() {
    let vars = CommonVars::new();
    let start = date(5, Month::January, 2023);
    let end = date(5, Month::April, 2023);
    let case = Case {
        swap_type: Receiver,
        start,
        end,
        overnight: false,
        margin: 0.0,
        gearing: 1.0,
        payment_delay: 0,
    };
    let trs = vars.create_trs(&case, 1.0e7).unwrap();
    let actual = EquityTotalReturnSwap::equity_leg_npv(&vars.price(&trs)).unwrap();
    let index = trs.equity_index();
    let discount = vars.interest.discount(end, false).unwrap();
    let fixing = |d| index.fixing(d, vars.today, false).unwrap();
    let expected = (fixing(end) / fixing(start) - 1.0) * trs.nominal() * discount;
    assert_close("equity leg NPV", actual, expected, 1.0e-8);
}

/// C++ `testTRSNPV`: the legs' values are their discounted flows, signed
/// by the swap type, and add up to the swap's; all match QuantLib's.
#[test]
fn test_trs_npv() {
    let vars = CommonVars::new();
    let tolerance = 1.0e-2;
    for (case, quantlib) in cases() {
        let trs = vars.create_trs(&case, 1.0e7).unwrap();
        let name = trs.interest_rate_index().name();
        let results = vars.price(&trs);
        let scaling = if case.swap_type == Receiver {
            1.0
        } else {
            -1.0
        };
        let equity_leg = EquityTotalReturnSwap::equity_leg_npv(&results).unwrap();
        let replicated_equity =
            scaling * leg_npv(trs.equity_leg(), vars.interest.as_ref(), vars.today);
        assert_close(
            &format!("{name}: equity leg"),
            equity_leg,
            replicated_equity,
            tolerance,
        );
        let interest_leg = EquityTotalReturnSwap::interest_rate_leg_npv(&results).unwrap();
        let replicated_interest =
            -scaling * leg_npv(trs.interest_rate_leg(), vars.interest.as_ref(), vars.today);
        assert_close(
            &format!("{name}: interest leg"),
            interest_leg,
            replicated_interest,
            tolerance,
        );
        assert_close(
            &format!("{name}: NPV"),
            results.value,
            equity_leg + interest_leg,
            tolerance,
        );

        for (what, c, q) in [
            ("NPV", results.value, quantlib[0]),
            ("equity leg", equity_leg, quantlib[1]),
            ("interest leg", interest_leg, quantlib[2]),
        ] {
            assert_quantlib(&format!("{name}: {what} vs QuantLib"), c, q);
        }
    }
}

/// The swap's terms and legs: the equity flow pays the delay after the
/// schedule's end; a receiver receives the equity leg.
#[test]
fn test_trs_terms() {
    let vars = CommonVars::new();
    let (case, _) = cases().swap_remove(3);
    let trs = vars.create_trs(&case, 1.0e7).unwrap();
    assert_eq!(trs.swap_type(), Receiver);
    assert_eq!(trs.nominal(), 1.0e7);
    assert_eq!(trs.margin(), -0.005);
    assert_eq!(trs.gearing(), 1.0);
    assert_eq!(trs.payment_delay(), 2);
    assert_eq!(trs.payment_convention(), BusinessDayConvention::Following);
    assert!(trs.payment_calendar().is_some());
    assert_eq!(trs.day_counter().name(), "Actual/365 (Fixed)");
    assert_eq!(trs.schedule().len(), 2);
    assert_eq!(trs.equity_leg().len(), 1);
    // 30 April 2023 is a Sunday: the schedule ends on 1 May, paid on 3 May
    assert_eq!(trs.equity_leg()[0].date(), date(3, Month::May, 2023));
    let swap: &rustingale_instruments::Swap = trs.as_ref();
    assert!(!swap.payer(0).unwrap());
    assert!(swap.payer(1).unwrap());
    assert_eq!(trs.interest_rate_index().name(), "USDLibor3M Actual/360");
    // alive until the equity flow is paid; a flow on the evaluation date
    // has occurred, as in C++
    assert!(!trs.is_expired(date(2, Month::May, 2023)).unwrap());
    assert!(trs.is_expired(date(3, Month::May, 2023)).unwrap());

    // the default payment calendar is the schedule's
    let default = EquityTotalReturnSwap::builder(
        Payer,
        1.0e7,
        vars.schedule(case.start, case.end),
        Arc::clone(&vars.equity_index),
        vars.sofr.clone(),
        vars.day_count.clone(),
        0.0,
    )
    .build()
    .unwrap();
    assert!(default.payment_calendar().is_none());
    assert_eq!(
        default.payment_convention(),
        BusinessDayConvention::Unadjusted
    );
    assert_eq!(default.equity_leg()[0].date(), date(1, Month::May, 2023));
    assert_eq!(default.interest_rate_index().name(), "SOFRON Actual/360");
    let swap: &rustingale_instruments::Swap = default.as_ref();
    assert!(swap.payer(0).unwrap());
}
