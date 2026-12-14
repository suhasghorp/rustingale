//! Port of `test-suite/interestrates.cpp` (QuantLib v1.44).

#![allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]

use rustingale_core::{Compounding, Rate, Rounding, Size, Time};
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Date, Frequency, InterestRate};

fn time_to_days(t: Time) -> i32 {
    (t * 360.0).round() as i32
}

struct InterestRateData {
    r: Rate,
    comp: Compounding,
    freq: Frequency,
    t: Time,
    comp2: Compounding,
    freq2: Frequency,
    expected: Rate,
    precision: Size,
}

#[test]
fn test_conversions() {
    let cases = [
        // data from "Option Pricing Formulas", Haug, pp. 181-182
        InterestRateData {
            r: 0.0800,
            comp: Compounding::Compounded,
            freq: Frequency::Quarterly,
            t: 1.00,
            comp2: Compounding::Continuous,
            freq2: Frequency::Annual,
            expected: 0.0792,
            precision: 4,
        },
        InterestRateData {
            r: 0.1200,
            comp: Compounding::Continuous,
            freq: Frequency::Annual,
            t: 1.00,
            comp2: Compounding::Compounded,
            freq2: Frequency::Annual,
            expected: 0.1275,
            precision: 4,
        },
        InterestRateData {
            r: 0.0800,
            comp: Compounding::Compounded,
            freq: Frequency::Quarterly,
            t: 1.00,
            comp2: Compounding::Compounded,
            freq2: Frequency::Annual,
            expected: 0.0824,
            precision: 4,
        },
        InterestRateData {
            r: 0.0700,
            comp: Compounding::Compounded,
            freq: Frequency::Quarterly,
            t: 1.00,
            comp2: Compounding::Compounded,
            freq2: Frequency::Semiannual,
            expected: 0.0706,
            precision: 4,
        },
        // additional cases from test-suite/interestrates.cpp
        InterestRateData {
            r: 0.0100,
            comp: Compounding::Compounded,
            freq: Frequency::Annual,
            t: 1.00,
            comp2: Compounding::Simple,
            freq2: Frequency::Annual,
            expected: 0.0100,
            precision: 4,
        },
        InterestRateData {
            r: 0.0200,
            comp: Compounding::Simple,
            freq: Frequency::Annual,
            t: 1.00,
            comp2: Compounding::Compounded,
            freq2: Frequency::Annual,
            expected: 0.0200,
            precision: 4,
        },
        InterestRateData {
            r: 0.0300,
            comp: Compounding::Compounded,
            freq: Frequency::Semiannual,
            t: 0.50,
            comp2: Compounding::Simple,
            freq2: Frequency::Annual,
            expected: 0.0300,
            precision: 4,
        },
        InterestRateData {
            r: 0.0400,
            comp: Compounding::Simple,
            freq: Frequency::Annual,
            t: 0.50,
            comp2: Compounding::Compounded,
            freq2: Frequency::Semiannual,
            expected: 0.0400,
            precision: 4,
        },
        InterestRateData {
            r: 0.0500,
            comp: Compounding::Compounded,
            freq: Frequency::EveryFourthMonth,
            t: 1.0 / 3.0,
            comp2: Compounding::Simple,
            freq2: Frequency::Annual,
            expected: 0.0500,
            precision: 4,
        },
        InterestRateData {
            r: 0.0600,
            comp: Compounding::Simple,
            freq: Frequency::Annual,
            t: 1.0 / 3.0,
            comp2: Compounding::Compounded,
            freq2: Frequency::EveryFourthMonth,
            expected: 0.0600,
            precision: 4,
        },
        InterestRateData {
            r: 0.0500,
            comp: Compounding::Compounded,
            freq: Frequency::Quarterly,
            t: 0.25,
            comp2: Compounding::Simple,
            freq2: Frequency::Annual,
            expected: 0.0500,
            precision: 4,
        },
        InterestRateData {
            r: 0.0600,
            comp: Compounding::Simple,
            freq: Frequency::Annual,
            t: 0.25,
            comp2: Compounding::Compounded,
            freq2: Frequency::Quarterly,
            expected: 0.0600,
            precision: 4,
        },
        InterestRateData {
            r: 0.0700,
            comp: Compounding::Compounded,
            freq: Frequency::Bimonthly,
            t: 1.0 / 6.0,
            comp2: Compounding::Simple,
            freq2: Frequency::Annual,
            expected: 0.0700,
            precision: 4,
        },
        InterestRateData {
            r: 0.0800,
            comp: Compounding::Simple,
            freq: Frequency::Annual,
            t: 1.0 / 6.0,
            comp2: Compounding::Compounded,
            freq2: Frequency::Bimonthly,
            expected: 0.0800,
            precision: 4,
        },
        InterestRateData {
            r: 0.0900,
            comp: Compounding::Compounded,
            freq: Frequency::Monthly,
            t: 1.0 / 12.0,
            comp2: Compounding::Simple,
            freq2: Frequency::Annual,
            expected: 0.0900,
            precision: 4,
        },
        InterestRateData {
            r: 0.1000,
            comp: Compounding::Simple,
            freq: Frequency::Annual,
            t: 1.0 / 12.0,
            comp2: Compounding::Compounded,
            freq2: Frequency::Monthly,
            expected: 0.1000,
            precision: 4,
        },
    ];

    let d1 = Date::todays_date();

    for case in &cases {
        let ir = InterestRate::new(case.r, Actual360::default(), case.comp, case.freq).unwrap();
        let d2 = d1 + time_to_days(case.t);
        let rounding = Rounding::closest(case.precision as i32);

        let compoundf = ir.compound_factor_dates(d1, d2, None, None).unwrap();
        let disc = ir.discount_factor_dates(d1, d2, None, None).unwrap();
        assert!((disc - 1.0 / compoundf).abs() <= 1e-15);

        let ir2 = ir
            .equivalent_rate_dates(
                ir.day_counter().clone(),
                ir.compounding(),
                ir.frequency(),
                d1,
                d2,
                None,
                None,
            )
            .unwrap();
        assert!((ir.rate() - ir2.rate()).abs() <= 1e-15);
        assert_eq!(ir.day_counter(), ir2.day_counter());
        assert_eq!(ir.compounding(), ir2.compounding());
        assert_eq!(ir.frequency(), ir2.frequency());

        let ir3 = ir
            .equivalent_rate_dates(
                ir.day_counter().clone(),
                case.comp2,
                case.freq2,
                d1,
                d2,
                None,
                None,
            )
            .unwrap();
        let expected_ir = InterestRate::new(
            case.expected,
            ir.day_counter().clone(),
            case.comp2,
            case.freq2,
        )
        .unwrap();
        let r3 = rounding.round(ir3.rate());
        assert!(
            (r3 - expected_ir.rate()).abs() <= 1.0e-17,
            "calculated {r3}, expected {}",
            expected_ir.rate()
        );
        assert_eq!(ir3.day_counter(), expected_ir.day_counter());
        assert_eq!(ir3.compounding(), expected_ir.compounding());
        assert_eq!(ir3.frequency(), expected_ir.frequency());
    }

    let ir = InterestRate::new(
        0.03,
        Actual360::default(),
        Compounding::SimpleThenCompounded,
        Frequency::Semiannual,
    )
    .unwrap();
    let ir2 = InterestRate::new(
        0.03,
        Actual360::default(),
        Compounding::CompoundedThenSimple,
        Frequency::Semiannual,
    )
    .unwrap();
    let d2 = d1 + 360;

    for rate in [&ir, &ir2] {
        assert!(
            rate.discount_factor(1.0)
                .unwrap_err()
                .to_string()
                .contains("not supported")
        );
        assert!(
            rate.discount_factor_first_derivative(1.0)
                .unwrap_err()
                .to_string()
                .contains("not supported")
        );
        assert!(
            rate.discount_factor_second_derivative(1.0)
                .unwrap_err()
                .to_string()
                .contains("not supported")
        );
        assert!(
            rate.equivalent_rate_dates(
                rate.day_counter().clone(),
                Compounding::Simple,
                Frequency::Annual,
                d1,
                d2,
                None,
                None,
            )
            .unwrap_err()
            .to_string()
            .contains("not supported")
        );
    }
}
