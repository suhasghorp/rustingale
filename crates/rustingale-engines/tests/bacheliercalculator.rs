//! Port of QuantLib `test-suite/bacheliercalculator.cpp`.

use rustingale_core::{OptionType, PlainVanillaPayoff, Real};
use rustingale_engines::{BachelierCalculator, BlackCalculator};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};

fn calc(
    t: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
) -> BachelierCalculator {
    BachelierCalculator::new(t, strike, forward, std_dev, discount).unwrap()
}

#[test]
fn test_bachelier_calculator_basic_values() {
    use OptionType::{Call, Put};
    let tol = 1e-8;
    let values = [
        (Call, 100.0, 100.0, 20.0, 1.0, 7.9788456080286538),
        (Put, 100.0, 100.0, 20.0, 1.0, 7.9788456080286538),
        (Call, 90.0, 100.0, 20.0, 1.0, 13.955931148026121),
        (Put, 110.0, 100.0, 20.0, 1.0, 13.955931148026121),
        (Call, 110.0, 100.0, 20.0, 1.0, 3.9559311480261217),
        (Put, 90.0, 100.0, 20.0, 1.0, 3.9559311480261217),
        (Call, 100.0, 100.0, 0.0, 1.0, 0.0),
        (Put, 100.0, 100.0, 0.0, 1.0, 0.0),
        (Call, 0.0, 100.0, 20.0, 1.0, 100.00000106923312),
    ];
    for (t, strike, forward, std_dev, discount, reference) in values {
        let value1 = calc(t, strike, forward, std_dev, discount).value();
        let value2 = BachelierCalculator::with_payoff(
            &PlainVanillaPayoff::new(t, strike).into(),
            forward,
            std_dev,
            discount,
        )
        .unwrap()
        .value();
        assert!(
            (value1 - value2).abs() <= tol,
            "constructor mismatch {t} K={strike}"
        );
        assert!(
            (value1 - reference).abs() <= tol,
            "{t} K={strike} sd={std_dev}: {value1} vs {reference}"
        );
        if std_dev == 0.0 {
            let intrinsic = discount * (t.sign() * (forward - strike)).max(0.0);
            assert!((value1 - intrinsic).abs() <= tol);
        }
        assert!(value1 >= -tol);
    }
}

#[test]
fn test_bachelier_calculator_greeks() {
    let (forward, strike, std_dev, discount, spot, maturity) =
        (100.0, 105.0, 20.0, 0.95, 98.0, 1.0);
    let tol = 1e-6;
    let c = calc(OptionType::Call, strike, forward, std_dev, discount);
    let checks = [
        ("delta forward", c.delta_forward(), 0.38122899060122245),
        ("delta", c.delta(spot), 0.38900917408288),
        ("gamma forward", c.gamma_forward(), 0.018366735548135338),
        ("gamma", c.gamma(spot), 0.019124047842706517),
        (
            "theta",
            c.theta(spot, maturity).unwrap(),
            -4.3159316452046594,
        ),
        ("vega", c.vega(maturity).unwrap(), 0.36733471096270676),
        ("rho", c.rho(maturity).unwrap(), 32.682349793874224),
        (
            "elasticity forward",
            c.elasticity_forward(),
            7.0071783554334051,
        ),
        ("elasticity", c.elasticity(spot), 7.0071783554334042),
        (
            "itm cash probability",
            c.itm_cash_probability(),
            0.4012936743170763,
        ),
        (
            "itm asset probability",
            c.itm_asset_probability(),
            0.4012936743170763,
        ),
        (
            "dividend rho",
            c.dividend_rho(maturity).unwrap(),
            -38.122899060122243,
        ),
        (
            "strike sensitivity",
            c.strike_sensitivity(),
            -0.38122899060122245,
        ),
        ("strike gamma", c.strike_gamma(), 0.018366735548135338),
        ("vanna", c.vanna(maturity), 0.0048333514600356151),
        ("volga", c.volga(maturity), 0.0011479209717584586),
    ];
    for (name, calculated, expected) in checks {
        assert!(
            (calculated - expected).abs() <= tol,
            "call {name}: {calculated} vs {expected}"
        );
    }
}

#[test]
fn test_bachelier_calculator_put_call_parity() {
    let (forward, strike, std_dev, discount) = (100.0, 105.0, 25.0, 0.95);
    let call = calc(OptionType::Call, strike, forward, std_dev, discount).value();
    let put = calc(OptionType::Put, strike, forward, std_dev, discount).value();
    assert!((call - put - discount * (forward - strike)).abs() <= 1e-10);
}

#[test]
fn test_bachelier_calculator_edge_cases() {
    let tol = 1e-8;
    assert!(calc(OptionType::Call, 100.0, 100.0, 0.0, 1.0).value().abs() <= tol);
    let high_vol = calc(OptionType::Call, 100.0, 100.0, 200.0, 1.0).value();
    assert!((high_vol - 79.788456080286537).abs() <= tol, "{high_vol}");
    // negative strike
    let neg_strike = calc(OptionType::Call, -50.0, 100.0, 20.0, 1.0).value();
    assert!(neg_strike >= 150.0 - 10.0, "{neg_strike}");
    // negative forward: C++ only fails if value < -150 + 10, so any value >= -140 passes
    let neg_forward = calc(OptionType::Call, 50.0, -100.0, 20.0, 1.0).value();
    assert!(neg_forward >= -150.0 + 10.0, "{neg_forward}");
    let deep_itm = calc(OptionType::Call, 50.0, 100.0, 20.0, 1.0).value();
    assert!(deep_itm >= 50.0 - tol, "{deep_itm}");
    let deep_otm = calc(OptionType::Call, 150.0, 100.0, 20.0, 1.0).value();
    assert!((deep_otm - 0.040082743582562863).abs() <= tol, "{deep_otm}");
}

#[test]
fn test_bachelier_calculator_numerical_derivatives() {
    let (forward, strike, std_dev, discount, maturity) = (100.0, 100.0, 20.0, 0.95, 1.0);
    let (bump, tol) = (1e-4, 1e-3);
    let c = calc(OptionType::Call, strike, forward, std_dev, discount);
    let up = calc(OptionType::Call, strike, forward + bump, std_dev, discount);
    let down = calc(OptionType::Call, strike, forward - bump, std_dev, discount);

    let numerical_delta = (up.value() - down.value()) / (2.0 * bump);
    assert!((c.delta_forward() - numerical_delta).abs() <= tol);

    let numerical_gamma = (up.delta_forward() - down.delta_forward()) / (2.0 * bump);
    assert!((c.gamma_forward() - numerical_gamma).abs() <= tol);

    let vol_up = calc(OptionType::Call, strike, forward, std_dev + bump, discount);
    let vol_down = calc(OptionType::Call, strike, forward, std_dev - bump, discount);
    let numerical_vega = (vol_up.value() - vol_down.value()) / (2.0 * bump);
    let vega = c.vega(maturity).unwrap();
    assert!((vega - numerical_vega * maturity.sqrt()).abs() <= tol);

    let vanna_fd = (up.vega(maturity).unwrap() - down.vega(maturity).unwrap()) / (2.0 * bump);
    assert!((c.vanna(maturity) - vanna_fd).abs() <= tol);

    let volga_fd =
        (vol_up.vega(maturity).unwrap() - vol_down.vega(maturity).unwrap()) / (2.0 * bump);
    assert!((c.volga(maturity) - volga_fd).abs() <= tol);
}

#[test]
fn test_bachelier_calculator_against_analytical_formula() {
    let (forward, strike, std_dev, discount) = (100.0, 95.0, 15.0, 0.98);
    let value = calc(OptionType::Call, strike, forward, std_dev, discount).value();
    let d = (forward - strike) / std_dev;
    let big_n = CumulativeNormalDistribution::standard();
    let small_n = NormalDistribution::standard();
    let analytical = discount * ((forward - strike) * big_n.value(d) + std_dev * small_n.value(d));
    assert!(
        (value - analytical).abs() <= 1e-10,
        "{value} vs {analytical}"
    );
}

#[test]
fn test_bachelier_calculator_zero_volatility_greeks() {
    use OptionType::{Call, Put};
    let tol = 1e-10;
    let (forward, discount, spot, maturity) = (100.0, 1.0, 98.0, 1.0);
    let cases = [
        (Call, 90.0, "ITM Call"),
        (Put, 110.0, "ITM Put"),
        (Call, 100.0, "ATM Call"),
        (Put, 100.0, "ATM Put"),
        (Call, 90.0, "OTM Call"),
        (Put, 110.0, "OTM Put"),
        (Call, -10.0, "Negative Strike Call"),
        (Put, 200.0, "High Strike Put"),
    ];
    for (t, strike, description) in cases {
        let c = calc(t, strike, forward, 0.0, discount);
        let delta_forward = c.delta_forward();
        let greeks = [
            delta_forward,
            c.delta(spot),
            c.gamma_forward(),
            c.gamma(spot),
            c.vega(maturity).unwrap(),
            c.theta(spot, maturity).unwrap(),
            c.rho(maturity).unwrap(),
            c.dividend_rho(maturity).unwrap(),
        ];
        assert!(
            greeks.iter().all(|g| g.is_finite()),
            "{description}: {greeks:?}"
        );
        assert!(c.gamma_forward().abs() <= tol && c.gamma(spot).abs() <= tol);
        assert!(c.vega(maturity).unwrap().abs() <= tol, "{description}");
        if strike < forward - 5.0 && t == Call {
            assert!((0.99..=1.01).contains(&delta_forward), "{description}");
        }
        if strike > forward + 5.0 && t == Call {
            assert!(delta_forward.abs() <= tol, "{description}");
        }
        assert!(c.strike_sensitivity().is_finite() && c.strike_gamma().is_finite());
        let itm_cash = c.itm_cash_probability();
        assert!(itm_cash.is_finite() && c.itm_asset_probability().is_finite());
        let expected_prob = match t {
            Call if forward > strike => 1.0,
            Put if forward < strike => 1.0,
            _ if (forward - strike).abs() < tol => 0.5,
            _ => 0.0,
        };
        assert!(
            (itm_cash - expected_prob).abs() <= tol,
            "{description}: {itm_cash}"
        );
        assert!(c.vanna(maturity).abs() <= tol, "{description}");
        assert!(c.volga(maturity).abs() <= tol, "{description}");
    }
}

#[test]
fn test_bachelier_vs_black_convergence() {
    let (forward, strike, relative_vol, discount) = (100.0, 100.0, 0.01, 1.0);
    let bachelier = calc(
        OptionType::Call,
        strike,
        forward,
        relative_vol * forward,
        discount,
    )
    .value();
    let black = BlackCalculator::new(OptionType::Call, strike, forward, relative_vol, discount)
        .unwrap()
        .value();
    assert!(
        (bachelier - black).abs() / black <= 1e-2,
        "{bachelier} vs {black}"
    );
}

/// Not in C++: C++ infers call/put from `alpha >= 0`, so a put with `N(d) = 1`
/// (out of the money at zero vol, or deep out of the money) is valued as a call at
/// `F - K`. It must be worth nothing.
#[test]
fn test_bachelier_calculator_otm_put_with_unit_probability() {
    let zero_vol = calc(OptionType::Put, 90.0, 100.0, 0.0, 1.0);
    assert!(zero_vol.value().abs() < 1e-15, "{}", zero_vol.value());
    assert!(zero_vol.delta_forward().abs() < 1e-15);
    assert!(zero_vol.itm_cash_probability().abs() < 1e-15);
    let deep = calc(OptionType::Put, 50.0, 100.0, 5.0, 1.0);
    assert!(deep.value().abs() < 1e-15, "{}", deep.value());
}
