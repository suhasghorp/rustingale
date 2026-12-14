//! Port of QuantLib `test-suite/blackcalculator.cpp`.

use rustingale_core::{OptionType, PlainVanillaPayoff, Real};
use rustingale_engines::BlackCalculator;

fn calc(
    t: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
) -> BlackCalculator {
    BlackCalculator::new(t, strike, forward, std_dev, discount).unwrap()
}

#[test]
fn test_black_calculator_basic_values() {
    use OptionType::{Call, Put};
    let tol = 1e-8;
    let values = [
        (Call, 100.0, 100.0, 0.20, 1.0, 7.9655674554058038),
        (Put, 100.0, 100.0, 0.20, 1.0, 7.9655674554058038),
        (Call, 90.0, 100.0, 0.20, 1.0, 13.589108116054803),
        (Put, 110.0, 100.0, 0.20, 1.0, 14.292010941409899),
        (Call, 110.0, 100.0, 0.20, 1.0, 4.2920109414098846),
        (Put, 90.0, 100.0, 0.20, 1.0, 3.5891081160548062),
        (Call, 100.0, 100.0, 0.0, 1.0, 0.0),
        (Put, 100.0, 100.0, 0.0, 1.0, 0.0),
    ];
    for (t, strike, forward, std_dev, discount, reference) in values {
        let value1 = calc(t, strike, forward, std_dev, discount).value();
        let value2 = BlackCalculator::with_payoff(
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
fn test_black_calculator_greeks() {
    let (forward, strike, std_dev, discount, spot, maturity) =
        (100.0, 105.0, 0.20, 0.95, 98.0, 1.0);
    let tol = 1e-6;
    let c = calc(OptionType::Call, strike, forward, std_dev, discount);
    let checks = [
        ("delta forward", c.delta_forward(), 0.42063116955653351),
        ("delta", c.delta(spot).unwrap(), 0.42921547913932068),
        ("gamma forward", c.gamma_forward(), 0.018754435012086908),
        ("gamma", c.gamma(spot).unwrap(), 0.019527733248736884),
        ("theta", c.theta(spot, maturity).unwrap(), -4.31290436588883),
        ("vega", c.vega(maturity).unwrap(), 37.508870024173795),
        ("rho", c.rho(maturity).unwrap(), 36.452803157675653),
        (
            "elasticity forward",
            c.elasticity_forward(),
            7.4974624362037199,
        ),
        (
            "elasticity",
            c.elasticity(spot).unwrap(),
            7.4974624362037323,
        ),
        (
            "itm cash probability",
            c.itm_cash_probability(),
            0.36544163566592136,
        ),
        (
            "itm asset probability",
            c.itm_asset_probability(),
            0.44276965216477238,
        ),
        (
            "dividend rho",
            c.dividend_rho(maturity).unwrap(),
            -42.063116955653371,
        ),
        (
            "strike sensitivity",
            c.strike_sensitivity(),
            -0.34716955388262527,
        ),
        ("strike gamma", c.strike_gamma(), 0.017010825407788574),
        (
            "vanna",
            c.vanna(spot, maturity).unwrap(),
            0.65822482825836837,
        ),
        ("volga", c.volga(maturity).unwrap(), 9.2856964243177753),
    ];
    for (name, calculated, expected) in checks {
        assert!(
            (calculated - expected).abs() <= tol,
            "call {name}: {calculated} vs {expected}"
        );
    }
}

#[test]
fn test_black_calculator_put_call_parity() {
    let (forward, strike, std_dev, discount) = (100.0, 105.0, 0.25, 0.95);
    let call = calc(OptionType::Call, strike, forward, std_dev, discount).value();
    let put = calc(OptionType::Put, strike, forward, std_dev, discount).value();
    assert!((call - put - discount * (forward - strike)).abs() <= 1e-10);
}

#[test]
fn test_black_calculator_edge_cases() {
    let tol = 1e-10;
    assert!(calc(OptionType::Call, 100.0, 100.0, 0.0, 1.0).value().abs() <= tol);
    let high_vol = calc(OptionType::Call, 100.0, 100.0, 2.0, 1.0).value();
    assert!((high_vol - 68.268949213708595).abs() <= tol, "{high_vol}");
    let deep_itm = calc(OptionType::Call, 50.0, 100.0, 0.20, 1.0).value();
    assert!(deep_itm >= 50.0 - tol, "{deep_itm}");
    let deep_otm = calc(OptionType::Call, 150.0, 100.0, 0.20, 1.0).value();
    assert!((0.0..=10.0).contains(&deep_otm), "{deep_otm}");
}

#[test]
fn test_black_calculator_numerical_derivatives() {
    let (forward, strike, std_dev, discount, maturity) = (100.0, 100.0, 0.20, 0.95, 1.0);
    let (bump, tol) = (1e-4, 1e-3);
    let c = calc(OptionType::Call, strike, forward, std_dev, discount);
    let up = calc(OptionType::Call, strike, forward + bump, std_dev, discount);
    let down = calc(OptionType::Call, strike, forward - bump, std_dev, discount);

    let numerical_delta = (up.value() - down.value()) / (2.0 * bump);
    assert!((c.delta_forward() - numerical_delta).abs() <= tol);

    let numerical_gamma = (up.delta_forward() - down.delta_forward()) / (2.0 * bump);
    assert!((c.gamma_forward() - numerical_gamma).abs() <= tol);

    let vanna_fd = (up.vega(maturity).unwrap() - down.vega(maturity).unwrap()) / (2.0 * bump);
    let vanna = c.vanna(forward, maturity).unwrap();
    assert!(
        (vanna - vanna_fd).abs() <= tol,
        "vanna {vanna} vs {vanna_fd}"
    );

    let vol_up = calc(OptionType::Call, strike, forward, std_dev + bump, discount);
    let vol_down = calc(OptionType::Call, strike, forward, std_dev - bump, discount);
    let volga_fd =
        (vol_up.vega(maturity).unwrap() - vol_down.vega(maturity).unwrap()) / (2.0 * bump);
    let volga = c.volga(maturity).unwrap();
    assert!(
        (volga - volga_fd).abs() <= tol,
        "volga {volga} vs {volga_fd}"
    );
}

#[test]
fn test_black_calculator_zero_volatility_greeks() {
    use OptionType::{Call, Put};
    let tol = 1e-10;
    let (forward, discount, spot, maturity) = (100.0, 1.0, 98.0, 1.0);
    // (type, strike, description, expected delta)
    let cases = [
        (Call, 90.0, "ITM Call", 1.0),
        (Put, 110.0, "ITM Put", -1.0),
        (Call, 100.0, "ATM Call", 0.5),
        (Put, 100.0, "ATM Put", -0.5),
        (Call, 110.0, "OTM Call", 0.0),
        (Put, 90.0, "OTM Put", 0.0),
    ];
    for (t, strike, description, expected_delta) in cases {
        let c = calc(t, strike, forward, 0.0, discount);
        let delta_forward = c.delta_forward();
        // C++ declares the expected delta but never checks it; its OTM put would fail
        assert!(
            (delta_forward - discount * expected_delta).abs() <= tol,
            "{description}: delta forward {delta_forward}"
        );
        let greeks = [
            delta_forward,
            c.delta(spot).unwrap(),
            c.gamma_forward(),
            c.gamma(spot).unwrap(),
            c.vega(maturity).unwrap(),
            c.theta(spot, maturity).unwrap(),
            c.rho(maturity).unwrap(),
            c.dividend_rho(maturity).unwrap(),
        ];
        assert!(
            greeks.iter().all(|g| g.is_finite()),
            "{description}: {greeks:?}"
        );
        assert!(c.gamma_forward().abs() <= tol && c.gamma(spot).unwrap().abs() <= tol);
        assert!(c.vega(maturity).unwrap().abs() <= tol, "{description}");
        if strike < forward * 0.95 && t == Call {
            assert!((0.99..=1.01).contains(&delta_forward), "{description}");
        }
        if strike > forward * 1.05 && t == Call {
            assert!(delta_forward.abs() <= tol, "{description}");
        }
        assert!(c.strike_sensitivity().is_finite() && c.strike_gamma().is_finite());
        assert!(
            c.vanna(spot, maturity).unwrap().abs() <= tol,
            "{description}"
        );
        assert!(c.volga(maturity).unwrap().abs() <= tol, "{description}");
    }

    let small = calc(Call, 100.0, forward, 1e-12, discount);
    let (d, g, v) = (
        small.delta_forward(),
        small.gamma_forward(),
        small.vega(maturity).unwrap(),
    );
    assert!(d.is_finite() && g.is_finite() && v.is_finite());
    assert!((d - discount * 0.5).abs() <= 0.1, "{d}");
}

/// Not in C++: C++ infers call/put from `alpha >= 0`, which reads a zero-vol OTM put
/// (`alpha = -1 + N(d1) = 0`) as a call. Its deltas and strike sensitivity must
/// vanish.
#[test]
fn test_black_calculator_zero_volatility_otm_put_greeks() {
    let c = calc(OptionType::Put, 90.0, 100.0, 0.0, 0.9);
    assert!((c.value()).abs() < 1e-15);
    assert!((c.delta_forward()).abs() < 1e-15);
    assert!((c.delta(98.0).unwrap()).abs() < 1e-15);
    assert!((c.strike_sensitivity()).abs() < 1e-15);
    assert!((c.dividend_rho(1.0).unwrap()).abs() < 1e-15);
    let itm = calc(OptionType::Put, 110.0, 100.0, 0.0, 0.9);
    assert!((itm.delta_forward() + 0.9).abs() < 1e-15);
    assert!((itm.strike_sensitivity() - 0.9).abs() < 1e-15);
}

/// Not in C++ (which never prices these payoffs in this suite): the digital and gap
/// payoff branches against their closed forms.
#[test]
fn test_black_calculator_digital_and_gap_payoffs() {
    use rustingale_core::{AssetOrNothingPayoff, CashOrNothingPayoff, GapPayoff, StrikedPayoff};
    use rustingale_math::distributions::CumulativeNormalDistribution;
    let (forward, strike, std_dev, discount) = (100.0, 105.0, 0.25, 0.95);
    let n = CumulativeNormalDistribution::standard();
    let d1 = (forward / strike as Real).ln() / std_dev + 0.5 * std_dev;
    let d2 = d1 - std_dev;
    let value = |p: StrikedPayoff| {
        BlackCalculator::with_payoff(&p, forward, std_dev, discount)
            .unwrap()
            .value()
    };
    let close = |a: Real, b: Real| (a - b).abs() < 1e-12;

    let cash = value(CashOrNothingPayoff::new(OptionType::Call, strike, 10.0).into());
    assert!(close(cash, discount * 10.0 * n.value(d2)), "{cash}");
    let cash = value(CashOrNothingPayoff::new(OptionType::Put, strike, 10.0).into());
    assert!(close(cash, discount * 10.0 * n.value(-d2)), "{cash}");
    let asset = value(AssetOrNothingPayoff::new(OptionType::Call, strike).into());
    assert!(close(asset, discount * forward * n.value(d1)), "{asset}");
    let asset = value(AssetOrNothingPayoff::new(OptionType::Put, strike).into());
    assert!(close(asset, discount * forward * n.value(-d1)), "{asset}");
    let gap = value(GapPayoff::new(OptionType::Call, strike, 110.0).into());
    assert!(
        close(
            gap,
            discount * (forward * n.value(d1) - 110.0 * n.value(d2))
        ),
        "{gap}"
    );
    let gap = value(GapPayoff::new(OptionType::Put, strike, 110.0).into());
    assert!(
        close(
            gap,
            discount * (110.0 * n.value(-d2) - forward * n.value(-d1))
        ),
        "{gap}"
    );
}
