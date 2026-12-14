//! Port of QuantLib `test-suite/amortizingbond.cpp`.
//!
//! C++ reads cash-flow amounts at its global evaluation date; here the
//! fixed amounts do not depend on it, and the bond's dates serve.

use rustingale_cashflows::FixedRateLeg;
use rustingale_core::{Compounding, Real};
use rustingale_instruments::{
    AmortizingFixedRateBond, AmortizingFixedRateBondTerms, Bond, sinking_notionals,
    sinking_schedule,
};
use rustingale_time::calendars::{
    Brazil, BrazilMarket, NullCalendar, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{Actual360, ActualActual, ActualActualConvention, Business252};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, InterestRate,
    Month, Period, Schedule, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn schedule(start: Date, end: Date, frequency: Frequency, calendar: Calendar) -> Schedule {
    Schedule::new(
        start,
        end,
        Period::from_frequency(frequency).unwrap(),
        calendar,
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap()
}

#[test]
fn test_amortizing_fixed_rate_bond() {
    // the Excel pmt of a 360-month loan of 100 at each rate
    let rates = [
        0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12,
    ];
    let amounts = [
        0.277777778,
        0.321639520,
        0.369619473,
        0.421604034,
        0.477415295,
        0.536821623,
        0.599550525,
        0.665302495,
        0.733764574,
        0.804622617,
        0.877571570,
        0.952323396,
        1.028612597,
    ];
    let freq = Frequency::Monthly;
    // C++'s evaluation date, the test suite's 16 September 2015
    let ref_date = date(16, Month::September, 2015);
    let tolerance = 1.0e-6;
    let thirty_years = Period::new(30, TimeUnit::Years);
    for (&rate, &amount) in rates.iter().zip(&amounts) {
        let sch = sinking_schedule(
            ref_date,
            thirty_years,
            freq,
            Calendar::new(NullCalendar::new()),
        )
        .unwrap();
        let notionals = sinking_notionals(thirty_years, freq, rate, 100.0).unwrap();
        let bond = AmortizingFixedRateBond::new(AmortizingFixedRateBondTerms::new(
            0,
            notionals.clone(),
            sch,
            vec![rate],
            DayCounter::new(ActualActual::new(ActualActualConvention::ISMA)),
        ))
        .unwrap();
        let cashflows = bond.bond().cashflows();
        for k in 0..cashflows.len() / 2 {
            let coupon = cashflows[2 * k].amount(ref_date).unwrap();
            let principal = cashflows[2 * k + 1].amount(ref_date).unwrap();
            let total = coupon + principal;
            assert!(
                (total - amount).abs() <= tolerance,
                "rate {rate}, cash flow {k}: expected amount {amount}, calculated {total}"
            );
            let expected_coupon = notionals[k] * rate / 12.0;
            assert!(
                (coupon - expected_coupon).abs() <= tolerance,
                "rate {rate}, cash flow {k}: expected coupon {expected_coupon}, calculated {coupon}"
            );
        }
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "the cached data")]
fn test_brazilian_amortizing_fixed_rate_bond() {
    // RISF11 (BRRISFDBS005), from its fiduciary agent
    let notionals = vec![
        1000.0,
        983.33300000,
        966.66648898,
        950.00019204,
        933.33338867,
        916.66685434,
        900.00001759,
        883.33291726,
        866.66619177,
        849.99933423,
        833.33254728,
        816.66589633,
        799.99937871,
        783.33299165,
        766.66601558,
        749.99946306,
        733.33297499,
        716.66651646,
        699.99971995,
        683.33272661,
        666.66624140,
        649.99958536,
        633.33294599,
        616.66615618,
        599.99951997,
        583.33273330,
        566.66633377,
        549.99954356,
        533.33290739,
        516.66625403,
        499.99963400,
        483.33314619,
        466.66636930,
        449.99984658,
        433.33320226,
        416.66634063,
        399.99968700,
        383.33290004,
        366.66635221,
        349.99953317,
        333.33290539,
        316.66626012,
        299.99948151,
        283.33271031,
        266.66594695,
        249.99932526,
        233.33262024,
        216.66590450,
        199.99931312,
        183.33277035,
        166.66617153,
        149.99955437,
        133.33295388,
        116.66633464,
        99.99973207,
        83.33307672,
        66.66646137,
        49.99984602,
        33.33324734,
        16.66662367,
    ];
    let expected_amortizations = [
        16.66700000,
        16.66651102,
        16.66629694,
        16.66680337,
        16.66653432,
        16.66683675,
        16.66710033,
        16.66672548,
        16.66685753,
        16.66678695,
        16.66665095,
        16.66651761,
        16.66638706,
        16.66697606,
        16.66655251,
        16.66648807,
        16.66645852,
        16.66679651,
        16.66699333,
        16.66648520,
        16.66665604,
        16.66663937,
        16.66678981,
        16.66663620,
        16.66678667,
        16.66639952,
        16.66679021,
        16.66663617,
        16.66665336,
        16.66662002,
        16.66648780,
        16.66677688,
        16.66652271,
        16.66664432,
        16.66686163,
        16.66665363,
        16.66678696,
        16.66654783,
        16.66681904,
        16.66662777,
        16.66664527,
        16.66677860,
        16.66677119,
        16.66676335,
        16.66662168,
        16.66670502,
        16.66671573,
        16.66659137,
        16.66654276,
        16.66659882,
        16.66661715,
        16.66660049,
        16.66661924,
        16.66660257,
        16.66665534,
        16.66661534,
        16.66661534,
        16.66659867,
        16.66662367,
        16.66662367,
    ];
    let expected_coupons = [
        5.97950399, 4.85474255, 5.27619136, 5.18522454, 5.33753111, 5.24221882, 4.91231709,
        4.59116258, 4.73037674, 4.63940686, 4.54843737, 3.81920094, 4.78359948, 3.86733691,
        4.38439657, 4.09359456, 4.00262671, 4.28531030, 3.82068947, 3.55165259, 3.46502778,
        3.71720657, 3.62189368, 2.88388676, 3.58769952, 2.72800044, 3.38838360, 3.00196900,
        2.91100034, 3.08940793, 2.59877059, 2.63809514, 2.42551945, 2.45615766, 2.59111761,
        1.94857222, 2.28751141, 1.79268582, 2.19248291, 1.81913832, 1.90625855, 1.89350716,
        1.48110584, 1.62031828, 1.38600825, 1.23425366, 1.39521333, 1.06968563, 1.03950542,
        1.00065409, 0.90968563, 0.81871706, 0.79726493, 0.63678002, 0.57187676, 0.49829046,
        // changed from the source, which predates the "Black Awareness Day"
        // holiday
        0.31177086, 0.27290565, 0.19062560, 0.08662552,
    ];
    let issue_date = date(2, Month::March, 2020);
    let brazil = || Calendar::new(Brazil::new(BrazilMarket::Settlement));
    let sch = schedule(
        issue_date,
        date(2, Month::March, 2025),
        Frequency::Monthly,
        brazil(),
    );
    let coupon_rate = InterestRate::new(
        0.0675,
        DayCounter::new(Business252::new(brazil())),
        Compounding::Compounded,
        Frequency::Annual,
    )
    .unwrap();
    let coupons = FixedRateLeg::new(sch.clone())
        .with_notionals(notionals)
        .with_interest_rates(vec![coupon_rate])
        .with_payment_adjustment(BusinessDayConvention::Following)
        .build()
        .unwrap();
    let risf11 = Bond::new(0, sch.calendar().clone(), Some(issue_date), coupons).unwrap();
    let tolerance = 1.0e-6;
    let cashflows = risf11.cashflows();
    let eval = issue_date;
    for k in 0..cashflows.len() / 2 {
        let coupon = cashflows[2 * k].amount(eval).unwrap();
        assert!(
            (expected_coupons[k] - coupon).abs() <= tolerance,
            "cash flow {k}: expected coupon {}, calculated {coupon}",
            expected_coupons[k]
        );
        let amortization = cashflows[2 * k + 1].amount(eval).unwrap();
        assert!(
            (expected_amortizations[k] - amortization).abs() <= tolerance,
            "cash flow {k}: expected amortization {}, calculated {amortization}",
            expected_amortizations[k]
        );
    }
}

#[test]
fn test_amortizing_fixed_rate_bond_with_draw_down() {
    let issue_date = date(19, Month::May, 2012);
    let calendar = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
    let sch = schedule(
        issue_date,
        date(25, Month::May, 2017),
        Frequency::Semiannual,
        calendar.clone(),
    );
    let nominals: Vec<Real> = vec![
        100.0, 100.0, 100.5, 100.5, 101.5, 101.5, 90.0, 80.0, 70.0, 60.0,
    ];
    let leg = FixedRateLeg::new(sch)
        .with_notionals(nominals.clone())
        .with_coupon_rates(
            &[0.042],
            DayCounter::new(Actual360::new()),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .with_payment_adjustment(BusinessDayConvention::Unadjusted)
        .with_payment_calendar(calendar.clone())
        .build()
        .unwrap();
    let bond = Bond::new(3, calendar, Some(issue_date), leg).unwrap();
    let cfs = bond.cashflows();
    let eval = issue_date;
    let tolerance = 1e-8;
    for (index, expected, what) in [
        (2, nominals[1] - nominals[2], "first draw down"),
        (5, nominals[3] - nominals[4], "second draw down"),
        (8, nominals[5] - nominals[6], "first amortization"),
    ] {
        let calculated = cfs[index].amount(eval).unwrap();
        assert!(
            (calculated - expected).abs() <= tolerance,
            "Failed to calculate {what}: expected {expected}, calculated {calculated}"
        );
    }
}

// ---------------------------------------------------------------------------
// Rust-only checks.

#[test]
fn test_sinking_notionals_periods() {
    // one daily period in a day: the full notional, then nothing
    let one_day = Period::new(1, TimeUnit::Days);
    assert_eq!(
        sinking_notionals(one_day, Frequency::Daily, 0.05, 100.0).unwrap(),
        vec![100.0, 0.0]
    );
    // one notional per period, plus the final zero
    let notionals = sinking_notionals(
        Period::new(2, TimeUnit::Years),
        Frequency::Quarterly,
        0.04,
        100.0,
    )
    .unwrap();
    assert_eq!(notionals.len(), 9);
    assert_eq!(notionals[8], 0.0);
    // the level payment repays the last notional with its coupon
    let last = notionals[7];
    let payment = 100.0 * 0.01 / (1.0 - 1.01_f64.powi(-8));
    assert!((last * 1.01 - payment).abs() < 1e-10, "{last} vs {payment}");
    // weeks do not divide a year
    let err = sinking_notionals(
        Period::new(1, TimeUnit::Years),
        Frequency::Weekly,
        0.04,
        100.0,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("Bond frequency is incompatible with the maturity tenor"),
        "{err}"
    );
}

#[test]
fn test_amortizing_bond_terms() {
    let start = date(15, Month::January, 2020);
    let two_years = Period::new(2, TimeUnit::Years);
    let target = Calendar::new(rustingale_time::calendars::Target::new());
    let sch = sinking_schedule(start, two_years, Frequency::Semiannual, target).unwrap();
    let notionals = sinking_notionals(two_years, Frequency::Semiannual, 0.04, 100.0).unwrap();
    let base = AmortizingFixedRateBondTerms::new(
        2,
        notionals.clone(),
        sch,
        vec![0.04],
        DayCounter::new(Actual360::new()),
    );
    let plain = AmortizingFixedRateBond::new(base.clone()).unwrap();
    assert_eq!(plain.frequency(), Frequency::Semiannual);
    let eval = start;
    // half of each amortization redeemed
    let mut terms = base.clone();
    terms.redemptions = vec![50.0];
    let half = AmortizingFixedRateBond::new(terms).unwrap();
    for (p, h) in plain
        .bond()
        .redemptions()
        .iter()
        .zip(half.bond().redemptions())
    {
        assert!((p.amount(eval).unwrap() - 2.0 * h.amount(eval).unwrap()).abs() < 1e-12);
    }
    // coupons paid two business days late: 15 July 2020 is a Wednesday
    let mut terms = base;
    terms.payment_lag = 2;
    let lagged = AmortizingFixedRateBond::new(terms).unwrap();
    assert_eq!(
        plain.bond().cashflows()[0].date(),
        date(15, Month::July, 2020)
    );
    assert_eq!(
        lagged.bond().cashflows()[0].date(),
        date(17, Month::July, 2020)
    );
}
