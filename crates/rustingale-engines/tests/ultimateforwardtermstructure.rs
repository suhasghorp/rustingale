//! Integration tests for `UltimateForwardTermStructure`, ported from
//! `reference/QuantLib/test-suite/ultimateforwardtermstructure.cpp`.

use rustingale_core::{Compounding, Integer, Quote, Rate, Real, SimpleQuote};
use rustingale_currencies::EURCurrency;
use rustingale_engines::{SwapRateHelper, SwapRateHelperTerms};
use rustingale_indexes::IborIndex;
use rustingale_math::interpolations::{Extrapolator, LogLinear};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::bootstrap::{BootstrapHelper, BootstrapQuote, IterativeBootstrap};
use rustingale_termstructures::yields::{
    PiecewiseYieldCurve, UltimateForwardTermStructure, YieldBootstrapSolver, YieldBootstrapTrait,
    YieldTermStructure,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::SimpleDayCounter;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, InterestRate, Month, Period,
    TimeUnit,
};
use std::sync::Arc;

fn simple_quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

struct Datum {
    n: Integer,
    units: TimeUnit,
    rate: Rate,
}

struct CommonVars {
    settlement: Date,
    day_count: DayCounter,
    ftk_curve: Arc<dyn YieldTermStructure>,
    ufr_rate: Arc<dyn Quote>,
    fsp: Period,
    alpha: Real,
}

impl CommonVars {
    #[expect(clippy::too_many_lines)]
    fn new() -> Self {
        let settlement_days = 2;
        let business_convention = BusinessDayConvention::Unadjusted;
        let day_count = DayCounter::new(SimpleDayCounter::new());
        let calendar = Calendar::new(NullCalendar::new());
        let ccy = EURCurrency::new();
        let fixed_frequency = Frequency::Annual;
        let floating_tenor = Period::new(6, TimeUnit::Months);

        let index = IborIndex::new(
            "FTK_IDX",
            floating_tenor,
            settlement_days,
            ccy,
            calendar.clone(),
            business_convention,
            false,
            day_count.clone(),
        );

        let swap_data = [
            Datum {
                n: 1,
                units: TimeUnit::Years,
                rate: -0.00315,
            },
            Datum {
                n: 2,
                units: TimeUnit::Years,
                rate: -0.00205,
            },
            Datum {
                n: 3,
                units: TimeUnit::Years,
                rate: -0.00144,
            },
            Datum {
                n: 4,
                units: TimeUnit::Years,
                rate: -0.00068,
            },
            Datum {
                n: 5,
                units: TimeUnit::Years,
                rate: 0.00014,
            },
            Datum {
                n: 6,
                units: TimeUnit::Years,
                rate: 0.00103,
            },
            Datum {
                n: 7,
                units: TimeUnit::Years,
                rate: 0.00194,
            },
            Datum {
                n: 8,
                units: TimeUnit::Years,
                rate: 0.00288,
            },
            Datum {
                n: 9,
                units: TimeUnit::Years,
                rate: 0.00381,
            },
            Datum {
                n: 10,
                units: TimeUnit::Years,
                rate: 0.00471,
            },
            Datum {
                n: 12,
                units: TimeUnit::Years,
                rate: 0.0063,
            },
            Datum {
                n: 15,
                units: TimeUnit::Years,
                rate: 0.00808,
            },
            Datum {
                n: 20,
                units: TimeUnit::Years,
                rate: 0.00973,
            },
            Datum {
                n: 25,
                units: TimeUnit::Years,
                rate: 0.01035,
            },
            Datum {
                n: 30,
                units: TimeUnit::Years,
                rate: 0.01055,
            },
            Datum {
                n: 40,
                units: TimeUnit::Years,
                rate: 0.0103,
            },
            Datum {
                n: 50,
                units: TimeUnit::Years,
                rate: 0.0103,
            },
        ];

        let ufr = InterestRate::new(
            0.023,
            day_count.clone(),
            Compounding::Compounded,
            Frequency::Annual,
        )
        .unwrap();
        let ufr_cont = ufr
            .equivalent_rate(Compounding::Continuous, Frequency::Annual, 1.0)
            .unwrap()
            .rate();
        let ufr_rate: Arc<dyn Quote> = Arc::new(SimpleQuote::new(ufr_cont));
        let fsp = Period::new(20, TimeUnit::Years);
        let alpha = 0.1;

        let today = calendar.adjust(
            Date::from_ymd(2019, Month::March, 29).unwrap(),
            BusinessDayConvention::Following,
        );
        let settlement = calendar
            .advance(
                today,
                settlement_days as Integer,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();

        let instruments: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = swap_data
            .iter()
            .map(|d| {
                Arc::new(
                    SwapRateHelper::new(
                        simple_quote(d.rate),
                        Arc::new(index.clone()),
                        SwapRateHelperTerms::tenor(
                            Period::new(d.n, d.units),
                            calendar.clone(),
                            fixed_frequency,
                            business_convention,
                            day_count.clone(),
                        ),
                        today,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>
            })
            .collect();

        let mut ftk_curve = PiecewiseYieldCurve::from_reference_date(
            settlement,
            instruments,
            day_count.clone(),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
        )
        .unwrap();
        ftk_curve.enable_extrapolation();

        Self {
            settlement,
            day_count,
            ftk_curve: Arc::new(ftk_curve),
            ufr_rate,
            fsp,
            alpha,
        }
    }
}

fn calculate_llfr(ts: &dyn YieldTermStructure, fsp: Period) -> Arc<dyn Quote> {
    let omega = 8.0 / 15.0;
    let cut_off = ts.time_from_reference(ts.reference_date().checked_add_period(fsp).unwrap());
    let llfr_weights = [(25.0, 1.0), (30.0, 0.5), (40.0, 0.25), (50.0, 0.125)];
    let mut llfr = 0.0;
    for (ttm, weight) in llfr_weights {
        llfr += weight
            * ts.forward_rate_time(
                cut_off,
                ttm,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )
            .unwrap()
            .rate();
    }
    Arc::new(SimpleQuote::new(omega * llfr))
}

fn calculate_extrapolated_forward(t: Real, fsp: Real, llfr: Rate, ufr: Rate, alpha: Real) -> Rate {
    let delta_t = t - fsp;
    let beta = (1.0 - (-alpha * delta_t).exp()) / (alpha * delta_t);
    ufr + (llfr - ufr) * beta
}

fn check_dutch_bank_rates(
    expected_rates: &[Datum],
    rounding: Option<Integer>,
    compounding: Compounding,
    frequency: Frequency,
    tolerance: Real,
) {
    let vars = CommonVars::new();
    let llfr = calculate_llfr(&*vars.ftk_curve, vars.fsp);

    let ufr_ts = UltimateForwardTermStructure::with_rounding(
        vars.ftk_curve.clone(),
        llfr,
        vars.ufr_rate.clone(),
        vars.fsp,
        vars.alpha,
        rounding,
        compounding,
        frequency,
    )
    .unwrap();

    for d in expected_rates {
        let p = Period::new(d.n, d.units);
        let maturity = vars.settlement.checked_add_period(p).unwrap();
        let actual = ufr_ts
            .zero_rate(maturity, &vars.day_count, compounding, frequency, false)
            .unwrap()
            .rate();
        let expected = d.rate;
        assert!(
            (actual - expected).abs() <= tolerance,
            "unable to reproduce zero yield rate from UFR curve at {p}: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn test_dutch_central_bank_rates() {
    let expected_rates = [
        Datum {
            n: 10,
            units: TimeUnit::Years,
            rate: 0.00477,
        },
        Datum {
            n: 20,
            units: TimeUnit::Years,
            rate: 0.01004,
        },
        Datum {
            n: 30,
            units: TimeUnit::Years,
            rate: 0.01223,
        },
        Datum {
            n: 40,
            units: TimeUnit::Years,
            rate: 0.01433,
        },
        Datum {
            n: 50,
            units: TimeUnit::Years,
            rate: 0.01589,
        },
        Datum {
            n: 60,
            units: TimeUnit::Years,
            rate: 0.01702,
        },
        Datum {
            n: 70,
            units: TimeUnit::Years,
            rate: 0.01785,
        },
        Datum {
            n: 80,
            units: TimeUnit::Years,
            rate: 0.01849,
        },
        Datum {
            n: 90,
            units: TimeUnit::Years,
            rate: 0.01899,
        },
        Datum {
            n: 100,
            units: TimeUnit::Years,
            rate: 0.01939,
        },
    ];
    check_dutch_bank_rates(
        &expected_rates,
        None,
        Compounding::Compounded,
        Frequency::Annual,
        1.0e-4,
    );
}

#[test]
fn test_dutch_central_bank_rates_with_rounding() {
    let expected_rates = [
        Datum {
            n: 10,
            units: TimeUnit::Years,
            rate: 0.005,
        },
        Datum {
            n: 20,
            units: TimeUnit::Years,
            rate: 0.01,
        },
        Datum {
            n: 30,
            units: TimeUnit::Years,
            rate: 0.012,
        },
        Datum {
            n: 40,
            units: TimeUnit::Years,
            rate: 0.014,
        },
        Datum {
            n: 50,
            units: TimeUnit::Years,
            rate: 0.016,
        },
        Datum {
            n: 60,
            units: TimeUnit::Years,
            rate: 0.017,
        },
        Datum {
            n: 70,
            units: TimeUnit::Years,
            rate: 0.018,
        },
        Datum {
            n: 80,
            units: TimeUnit::Years,
            rate: 0.018,
        },
        Datum {
            n: 90,
            units: TimeUnit::Years,
            rate: 0.019,
        },
        Datum {
            n: 100,
            units: TimeUnit::Years,
            rate: 0.019,
        },
    ];
    check_dutch_bank_rates(
        &expected_rates,
        Some(3),
        Compounding::Compounded,
        Frequency::Annual,
        1.0e-12,
    );
}

#[test]
fn test_dutch_central_bank_rates_with_rounding_and_continuous_compounding() {
    let expected_rates = [
        Datum {
            n: 10,
            units: TimeUnit::Years,
            rate: 0.00477,
        },
        Datum {
            n: 20,
            units: TimeUnit::Years,
            rate: 0.01002,
        },
        Datum {
            n: 30,
            units: TimeUnit::Years,
            rate: 0.01211,
        },
        Datum {
            n: 40,
            units: TimeUnit::Years,
            rate: 0.01417,
        },
        Datum {
            n: 50,
            units: TimeUnit::Years,
            rate: 0.01571,
        },
        Datum {
            n: 60,
            units: TimeUnit::Years,
            rate: 0.01683,
        },
        Datum {
            n: 70,
            units: TimeUnit::Years,
            rate: 0.01766,
        },
        Datum {
            n: 80,
            units: TimeUnit::Years,
            rate: 0.01829,
        },
        Datum {
            n: 90,
            units: TimeUnit::Years,
            rate: 0.01878,
        },
        Datum {
            n: 100,
            units: TimeUnit::Years,
            rate: 0.01917,
        },
    ];
    check_dutch_bank_rates(
        &expected_rates,
        Some(5),
        Compounding::Continuous,
        Frequency::NoFrequency,
        1.0e-12,
    );
}

#[test]
fn test_extrapolated_forward() {
    let vars = CommonVars::new();
    let llfr = simple_quote(0.0125);
    let ufr_ts = UltimateForwardTermStructure::new(
        vars.ftk_curve.clone(),
        llfr.clone(),
        vars.ufr_rate.clone(),
        vars.fsp,
        vars.alpha,
    )
    .unwrap();
    let cut_off = ufr_ts.time_from_reference(
        ufr_ts
            .reference_date()
            .checked_add_period(vars.fsp)
            .unwrap(),
    );

    for yr in [20, 30, 40, 50, 60, 70, 80, 90, 100] {
        let maturity = vars
            .settlement
            .checked_add_period(Period::new(yr, TimeUnit::Years))
            .unwrap();
        let t = ufr_ts.time_from_reference(maturity);
        if (t - cut_off).abs() < 1.0e-12 {
            // In C++ `calculateExtrapolatedForward(t == cutOff)` yields `0/0 = NaN`, and `fabs(a - NaN) > tol` is false.
            continue;
        }

        let actual = ufr_ts
            .forward_rate_time(
                cut_off,
                t,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )
            .unwrap()
            .rate();
        let expected = calculate_extrapolated_forward(
            t,
            cut_off,
            llfr.value().unwrap(),
            vars.ufr_rate.value().unwrap(),
            vars.alpha,
        );
        assert!(
            (actual - expected).abs() <= 1.0e-10,
            "unable to replicate forward rate at {yr}Y: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn test_zero_rate_at_first_smoothing_point() {
    let vars = CommonVars::new();
    let llfr = simple_quote(0.0125);
    let ufr_ts = UltimateForwardTermStructure::new(
        vars.ftk_curve.clone(),
        llfr,
        vars.ufr_rate.clone(),
        vars.fsp,
        vars.alpha,
    )
    .unwrap();
    let cut_off = ufr_ts.time_from_reference(
        ufr_ts
            .reference_date()
            .checked_add_period(vars.fsp)
            .unwrap(),
    );

    let actual = ufr_ts
        .zero_rate_time(
            cut_off,
            Compounding::Continuous,
            Frequency::NoFrequency,
            true,
        )
        .unwrap()
        .rate();
    let expected = vars
        .ftk_curve
        .zero_rate_time(
            cut_off,
            Compounding::Continuous,
            Frequency::NoFrequency,
            true,
        )
        .unwrap()
        .rate();
    assert!(
        (actual - expected).abs() <= 1.0e-10,
        "unable to replicate zero rate on FSP: actual={actual}, expected={expected}"
    );
}

#[test]
fn test_that_inspectors_equal_to_base_curve() {
    let vars = CommonVars::new();
    let llfr = simple_quote(0.0125);
    let ufr_ts = UltimateForwardTermStructure::new(
        vars.ftk_curve.clone(),
        llfr,
        vars.ufr_rate.clone(),
        vars.fsp,
        vars.alpha,
    )
    .unwrap();

    assert_eq!(ufr_ts.day_counter(), vars.ftk_curve.day_counter());
    assert_eq!(ufr_ts.reference_date(), vars.ftk_curve.reference_date());
    assert_ne!(ufr_ts.max_date(), vars.ftk_curve.max_date());
    assert!((ufr_ts.max_time() - vars.ftk_curve.max_time()).abs() > 1e-12);
}

#[test]
fn test_exception_when_fsp_less_or_equal_zero() {
    let vars = CommonVars::new();
    let llfr = simple_quote(0.0125);

    assert!(
        UltimateForwardTermStructure::new(
            vars.ftk_curve.clone(),
            llfr.clone(),
            vars.ufr_rate.clone(),
            Period::new(0, TimeUnit::Years),
            vars.alpha,
        )
        .is_err()
    );

    assert!(
        UltimateForwardTermStructure::new(
            vars.ftk_curve,
            llfr,
            vars.ufr_rate,
            Period::new(-1, TimeUnit::Years),
            vars.alpha,
        )
        .is_err()
    );
}

#[test]
fn test_observability_dynamic_quotes() {
    let vars = CommonVars::new();
    let llfr = Arc::new(BootstrapQuote::new(0.0125));
    let ufr = Arc::new(BootstrapQuote::new(0.02));
    let ufr_ts = UltimateForwardTermStructure::new(
        vars.ftk_curve,
        llfr.clone(),
        ufr.clone(),
        vars.fsp,
        vars.alpha,
    )
    .unwrap();

    let t = 40.0;
    let z0 = ufr_ts
        .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();

    llfr.set_value(0.012);
    let z1 = ufr_ts
        .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();
    assert!((z1 - z0).abs() > 1e-6, "LLFR update did not propagate");

    ufr.set_value(0.019);
    let z2 = ufr_ts
        .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();
    assert!((z2 - z1).abs() > 1e-6, "UFR update did not propagate");
}
