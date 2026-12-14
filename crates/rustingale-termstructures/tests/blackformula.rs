//! Port of `reference/QuantLib/test-suite/blackformula.cpp`.
//!
//! The C++ overloads taking a `PlainVanillaPayoff` are called with its option type
//! and strike; C++ default arguments are spelled out.

use rustingale_core::{OptionType, Real, Time};
use rustingale_termstructures::black_formula::{
    bachelier_black_formula, bachelier_black_formula_asset_itm_probability,
    bachelier_black_formula_forward_derivative, bachelier_black_formula_implied_vol,
    bachelier_black_formula_implied_vol_choi, black_formula, black_formula_asset_itm_probability,
    black_formula_cash_itm_probability, black_formula_forward_derivative,
    black_formula_implied_std_dev, black_formula_implied_std_dev_approximation_rs,
    black_formula_implied_std_dev_chambers, black_formula_implied_std_dev_li_rs,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};

const TYPES: [OptionType; 2] = [OptionType::Call, OptionType::Put];

#[test]
fn test_bachelier_implied_vol() {
    let (forward, bpvol, tte, discount) = (1.0, 0.01, 10.0_f64, 0.95);
    let std_dev = bpvol * tte.sqrt();
    let option_type = OptionType::Call;
    for d in [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0] {
        let strike = forward - d * bpvol * tte.sqrt();
        let call_prem =
            bachelier_black_formula(option_type, strike, forward, std_dev, discount).unwrap();

        let implied = bachelier_black_formula_implied_vol_choi(
            option_type,
            strike,
            forward,
            tte,
            call_prem,
            discount,
        )
        .unwrap();
        assert!(
            (bpvol - implied).abs() <= 1.0e-12,
            "Choi: expected {bpvol}, realised {implied}"
        );

        let exact = bachelier_black_formula_implied_vol(
            option_type,
            strike,
            forward,
            tte,
            call_prem,
            discount,
        )
        .unwrap();
        assert!(
            (bpvol - exact).abs() <= 1.0e-15,
            "exact: expected {bpvol}, realised {exact}"
        );
    }
}

#[test]
fn test_chambers_implied_vol() {
    let displacements = [0.0000, 0.0010, 0.0050, 0.0100, 0.0200];
    let forwards = [-0.0010, 0.0000, 0.0050, 0.0100, 0.0200, 0.0500];
    let strikes = [
        -0.0100, -0.0050, -0.0010, 0.0000, 0.0010, 0.0050, 0.0100, 0.0200, 0.0500, 0.1000,
    ];
    let std_devs = [
        0.10, 0.15, 0.20, 0.30, 0.50, 0.60, 0.70, 0.80, 1.00, 1.50, 2.00,
    ];
    let discounts = [1.00, 0.95, 0.80, 1.10];
    let tol = 5.0e-4;

    for option_type in TYPES {
        for displacement in displacements {
            for forward in forwards {
                for strike in strikes {
                    if forward + displacement <= 0.0 || strike + displacement <= 0.0 {
                        continue;
                    }
                    for std_dev in std_devs {
                        for discount in discounts {
                            let premium = black_formula(
                                option_type,
                                strike,
                                forward,
                                std_dev,
                                discount,
                                displacement,
                            )
                            .unwrap();
                            let atm_premium = black_formula(
                                option_type,
                                forward,
                                forward,
                                std_dev,
                                discount,
                                displacement,
                            )
                            .unwrap();
                            let i_std_dev = black_formula_implied_std_dev_chambers(
                                option_type,
                                strike,
                                forward,
                                premium,
                                atm_premium,
                                discount,
                                displacement,
                            )
                            .unwrap();
                            let mut moneyness = (strike + displacement) / (forward + displacement);
                            if moneyness > 1.0 {
                                moneyness = 1.0 / moneyness;
                            }
                            let error = (i_std_dev - std_dev) / std_dev * moneyness;
                            assert!(
                                error <= tol,
                                "Chambers-Nawalkha {option_type:?} displacement={displacement} \
                                 forward={forward} strike={strike} discount={discount} \
                                 stddev={std_dev}: result {i_std_dev}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_radoicic_stefanica_implied_vol() {
    let t: Time = 1.7;
    let df = (-0.1 * t).exp();
    let (forward, vol) = (100.0, 0.3);
    let std_dev = vol * t.sqrt();
    let tol = 0.02;
    for strike in [
        50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0, 300.0,
    ] {
        for option_type in TYPES {
            let market_value =
                black_formula(option_type, strike, forward, std_dev, df, 0.0).unwrap();
            let est_vol = black_formula_implied_std_dev_approximation_rs(
                option_type,
                strike,
                forward,
                market_value,
                df,
                0.0,
            )
            .unwrap()
                / t.sqrt();
            let error = (est_vol - vol).abs();
            assert!(
                error <= tol,
                "Radoicic-Stefanica {option_type:?} strike {strike}: result {est_vol}, error {error}"
            );
        }
    }
}

#[test]
fn test_radoicic_stefanica_lower_bound() {
    // figure 3.1 of Gatheral, Matic, Radoicic, Stefanica, "Tighter Bounds for
    // Implied Volatility"
    let (forward, k) = (1.0_f64, 1.2_f64);
    let strike = k.exp() * forward;
    // C++ steps s += 0.01 from 0.17 while s < 2.9; accumulate the same way
    let mut s = 0.17;
    while s < 2.9 {
        let c = black_formula(OptionType::Call, strike, forward, s, 1.0, 0.0).unwrap();
        let estimate = black_formula_implied_std_dev_approximation_rs(
            OptionType::Call,
            strike,
            forward,
            c,
            1.0,
            0.0,
        )
        .unwrap();
        let error = s - estimate;
        assert!(
            !estimate.is_nan() && error.abs() <= 0.05,
            "stdDev {s}: Radoicic-Stefanica estimate {estimate}, error {error}"
        );
        assert!(
            c <= 1e-6 || error >= 0.0,
            "stdDev {s}: Radoicic-Stefanica estimate {estimate} is not a lower bound"
        );
        s += 0.01;
    }
}

#[test]
fn test_implied_vol_adaptive_successive_over_relaxation() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(12, Month::July, 2017).unwrap();
    let exercise_date = today
        .checked_add_period(Period::new(15, TimeUnit::Months))
        .unwrap();
    let exercise_time = dc.year_fraction(today, exercise_date);
    let r_ts = FlatForward::continuous(today, 0.10, dc.clone()).unwrap();
    let q_ts = FlatForward::continuous(today, 0.06, dc).unwrap();
    let df = r_ts.discount(exercise_date, false).unwrap();
    let std_dev = 0.20 * exercise_time.sqrt();
    let forward = 100.0 * q_ts.discount(exercise_date, false).unwrap() / df;
    let tol = 1e-8;

    for strike in [
        50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0,
    ] {
        for option_type in TYPES {
            for displacement in [0.0, 25.0, 50.0, 100.0] {
                let market_value =
                    black_formula(option_type, strike, forward, std_dev, df, displacement).unwrap();
                let implied = black_formula_implied_std_dev_li_rs(
                    option_type,
                    strike,
                    forward,
                    market_value,
                    df,
                    displacement,
                    None,
                    1.0,
                    tol,
                    100,
                )
                .unwrap();
                let error = (implied - std_dev).abs();
                assert!(
                    error <= 10.0 * tol,
                    "{option_type:?} strike {strike} displacement {displacement}: \
                     implied std dev {implied}, expected {std_dev}"
                );
            }
        }
    }
}

/// Mean-value-theorem check of an analytic forward derivative against the
/// forward-bumped premium difference.
fn assert_forward_derivative(
    what: &str,
    strikes: &[Real],
    derivative: impl Fn(Real, Real) -> Real,
    premium: impl Fn(Real, Real) -> Real,
) {
    let (forward, bump, epsilon) = (1.0, 0.0001, 1.0e-10);
    for &strike in strikes {
        let delta = derivative(strike, forward);
        let bumped_delta = derivative(strike, forward + bump);
        let delta_approx = (premium(strike, forward + bump) - premium(strike, forward)) / bump;
        assert!(
            delta.max(bumped_delta) + epsilon > delta_approx
                && delta_approx > delta.min(bumped_delta) - epsilon,
            "{what}, strike {strike}: analytical delta {delta}, approximated {delta_approx}"
        );
    }
}

fn assert_black_formula_forward_derivative(option_type: OptionType, strikes: &[Real], bpvol: Real) {
    let std_dev = bpvol * 10.0_f64.sqrt();
    let (discount, displacement) = (0.95, 0.01);
    assert_forward_derivative(
        &format!("Black {option_type:?}"),
        strikes,
        |k, f| {
            black_formula_forward_derivative(option_type, k, f, std_dev, discount, displacement)
                .unwrap()
        },
        |k, f| black_formula(option_type, k, f, std_dev, discount, displacement).unwrap(),
    );
}

fn assert_bachelier_forward_derivative(option_type: OptionType, strikes: &[Real], bpvol: Real) {
    let std_dev = bpvol * 10.0_f64.sqrt();
    let discount = 0.95;
    assert_forward_derivative(
        &format!("Bachelier {option_type:?}"),
        strikes,
        |k, f| {
            bachelier_black_formula_forward_derivative(option_type, k, f, std_dev, discount)
                .unwrap()
        },
        |k, f| bachelier_black_formula(option_type, k, f, std_dev, discount).unwrap(),
    );
}

const BLACK_STRIKES: [Real; 5] = [0.1, 0.5, 1.0, 2.0, 3.0];
const BACHELIER_STRIKES: [Real; 9] = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0];

#[test]
fn test_black_formula_forward_derivative() {
    for option_type in TYPES {
        assert_black_formula_forward_derivative(option_type, &BLACK_STRIKES, 0.1);
    }
}

#[test]
fn test_black_formula_forward_derivative_with_zero_strike() {
    for option_type in TYPES {
        assert_black_formula_forward_derivative(option_type, &[0.0], 0.1);
    }
}

#[test]
fn test_black_formula_forward_derivative_with_zero_volatility() {
    for option_type in TYPES {
        assert_black_formula_forward_derivative(option_type, &BLACK_STRIKES, 0.0);
    }
}

#[test]
fn test_bachelier_black_formula_forward_derivative() {
    for option_type in TYPES {
        assert_bachelier_forward_derivative(option_type, &BACHELIER_STRIKES, 0.001);
    }
}

#[test]
fn test_bachelier_black_formula_forward_derivative_with_zero_volatility() {
    for option_type in TYPES {
        assert_bachelier_forward_derivative(option_type, &BACHELIER_STRIKES, 0.0);
    }
}

#[test]
fn test_itm_probabilities_with_zero_volatility() {
    let cases = [
        (OptionType::Call, 0.03, 0.05),
        (OptionType::Call, 0.05, 0.03),
        (OptionType::Put, 0.03, 0.05),
        (OptionType::Put, 0.05, 0.03),
        (OptionType::Call, 90.0, 100.0),
        (OptionType::Put, 90.0, 100.0),
    ];
    let tiny_std_dev = 1.0e-8;
    for (option_type, strike, forward) in cases {
        let theta = if option_type == OptionType::Call {
            1.0
        } else {
            -1.0
        };
        let expected = if theta * (forward - strike) > 0.0 {
            1.0
        } else {
            0.0
        };
        let probabilities = |std_dev: Real| {
            [
                (
                    "Black cash",
                    black_formula_cash_itm_probability(option_type, strike, forward, std_dev, 0.0),
                ),
                (
                    "Black asset",
                    black_formula_asset_itm_probability(option_type, strike, forward, std_dev, 0.0),
                ),
                (
                    "Bachelier asset",
                    bachelier_black_formula_asset_itm_probability(
                        option_type,
                        strike,
                        forward,
                        std_dev,
                    ),
                ),
            ]
        };
        for ((name, limit), (_, result)) in probabilities(tiny_std_dev)
            .into_iter()
            .zip(probabilities(0.0))
        {
            let (limit, result) = (limit.unwrap(), result.unwrap());
            assert!(
                (limit - expected).abs() <= 1.0e-12,
                "unexpected {name} probability with tiny std dev"
            );
            assert!(
                (result - expected).abs() <= 1.0e-12,
                "{name} in-the-money probability with zero std dev, {option_type:?} strike {strike} \
                 forward {forward}: {result}, expected {expected}"
            );
        }
    }
}

#[test]
fn test_bachelier_implied_vol_at_intrinsic() {
    // deep in the money the Bachelier price rounds to intrinsic, so the inverted
    // time value can be a few ulps below zero; it must still invert
    let (tte, vol) = (0.01_f64, 1e-5);
    for forward in [-0.01, 0.005, 0.05, 1.0] {
        for offset in [0.01, 0.03, 0.07] {
            for option_type in TYPES {
                let strike = if option_type == OptionType::Call {
                    forward - offset
                } else {
                    forward + offset
                };
                let price =
                    bachelier_black_formula(option_type, strike, forward, vol * tte.sqrt(), 1.0)
                        .unwrap();
                let implied = bachelier_black_formula_implied_vol(
                    option_type,
                    strike,
                    forward,
                    tte,
                    price,
                    1.0,
                );
                assert!(
                    matches!(implied, Ok(v) if v >= 0.0),
                    "{option_type:?} forward {forward} strike {strike}: {implied:?}"
                );
            }
        }
    }
}

#[test]
fn test_deep_in_the_money_prices_not_below_intrinsic() {
    let cases = [
        (OptionType::Call, 50.0, 100.0),
        (OptionType::Put, 100.0, 50.0),
        (OptionType::Call, 0.03, 0.05),
        (OptionType::Put, 0.05, 0.03),
        (OptionType::Call, 1000.0, 1234.5),
        (OptionType::Put, 1234.5, 1000.0),
    ];
    for (option_type, strike, forward) in cases {
        let theta = if option_type == OptionType::Call {
            1.0
        } else {
            -1.0
        };
        let moneyness: Real = theta * (forward - strike);
        for discount in [1.0, 0.97] {
            let intrinsic = discount * moneyness.max(0.0);
            // both d1 and d2 are above 20
            let black = black_formula(option_type, strike, forward, 0.01, discount, 0.0).unwrap();
            assert!(
                black >= intrinsic,
                "Black price for strike {strike}, forward {forward}, discount {discount} is below \
                 intrinsic by {}",
                intrinsic - black
            );
            // (forward - strike)/stdDev is 20
            let bachelier =
                bachelier_black_formula(option_type, strike, forward, moneyness / 20.0, discount)
                    .unwrap();
            assert!(
                bachelier >= intrinsic,
                "Bachelier price for strike {strike}, forward {forward}, discount {discount} is \
                 below intrinsic by {}",
                intrinsic - bachelier
            );
        }
    }
}

#[test]
fn test_implied_std_dev_approximation_rs_stays_finite() {
    let forward = 1.0;
    for ratio in [1.01, 1.1, 1.5, 2.0, 3.0, 5.0, 10.0] {
        let strike = forward / ratio;
        for std_dev in [0.01, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5] {
            for option_type in TYPES {
                let price = black_formula(option_type, strike, forward, std_dev, 1.0, 0.0).unwrap();
                let approx = black_formula_implied_std_dev_approximation_rs(
                    option_type,
                    strike,
                    forward,
                    price,
                    1.0,
                    0.0,
                )
                .unwrap();
                assert!(
                    approx.is_finite() && approx >= 0.0,
                    "RS approximation {approx} for strike {strike}, std dev {std_dev}, price {price}"
                );
            }
        }
    }
}

#[test]
#[expect(
    clippy::float_cmp,
    reason = "C++ requires the exact intrinsic result, 0"
)]
fn test_implied_std_dev_li_rs_at_intrinsic() {
    let forward = 1.0;
    for ratio in [1.5, 2.0, 5.0, 10.0] {
        let strike = forward / ratio;
        for std_dev in [1e-7, 1e-4, 0.01] {
            let price =
                black_formula(OptionType::Call, strike, forward, std_dev, 1.0, 0.0).unwrap();
            let expected = black_formula_implied_std_dev(
                OptionType::Call,
                strike,
                forward,
                price,
                1.0,
                0.0,
                None,
                1.0e-6,
                100,
            )
            .unwrap();
            if expected != 0.0 {
                continue;
            }
            let calculated = black_formula_implied_std_dev_li_rs(
                OptionType::Call,
                strike,
                forward,
                price,
                1.0,
                0.0,
                None,
                1.0,
                1.0e-6,
                100,
            );
            assert!(
                matches!(calculated, Ok(v) if v == expected),
                "Li-RS at intrinsic, strike {strike}, std dev {std_dev}, price {price}: \
                 {calculated:?}, expected {expected}"
            );
        }
    }
}
