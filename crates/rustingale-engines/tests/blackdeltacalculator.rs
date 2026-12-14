//! Port of QuantLib `test-suite/blackdeltacalculator.cpp`.

use rustingale_core::{OptionType, Real};
use rustingale_engines::BlackCalculator;
use rustingale_termstructures::{AtmType, BlackDeltaCalculator, DeltaType};

/// `(option type, delta type, spot, domestic df, foreign df, std dev, strike, delta)`.
type DeltaData = (OptionType, DeltaType, Real, Real, Real, Real, Real, Real);

const DELTA_VALUES: [DeltaData; 14] = {
    use DeltaType::{Fwd, PaFwd, PaSpot, Spot};
    use OptionType::{Call, Put};
    [
        // values from a parallel implementation in R
        (
            Call, Spot, 1.421, 0.997306, 0.992266, 0.1180654, 1.608080, 0.15,
        ),
        (
            Call, PaSpot, 1.421, 0.997306, 0.992266, 0.1180654, 1.600545, 0.15,
        ),
        (
            Call, Fwd, 1.421, 0.997306, 0.992266, 0.1180654, 1.609029, 0.15,
        ),
        (
            Call, PaFwd, 1.421, 0.997306, 0.992266, 0.1180654, 1.601550, 0.15,
        ),
        (
            Call, Spot, 122.121, 0.9695434, 0.9872347, 0.0887676, 119.8031, 0.67,
        ),
        (
            Call, PaSpot, 122.121, 0.9695434, 0.9872347, 0.0887676, 117.7096, 0.67,
        ),
        (
            Call, Fwd, 122.121, 0.9695434, 0.9872347, 0.0887676, 120.0592, 0.67,
        ),
        (
            Call, PaFwd, 122.121, 0.9695434, 0.9872347, 0.0887676, 118.0532, 0.67,
        ),
        (
            Put, Spot, 3.4582, 0.99979, 0.9250616, 0.3199034, 4.964924, -0.821,
        ),
        (
            Put, PaSpot, 3.4582, 0.99979, 0.9250616, 0.3199034, 3.778327, -0.821,
        ),
        (
            Put, Fwd, 3.4582, 0.99979, 0.9250616, 0.3199034, 4.51896, -0.821,
        ),
        (
            Put, PaFwd, 3.4582, 0.99979, 0.9250616, 0.3199034, 3.65728, -0.821,
        ),
        // JPYUSD, Castagna, "FX Options and Smile Risk" (Wiley 2009)
        (
            Put, Spot, 103.00, 0.99482, 0.98508, 0.07247845, 97.47, -0.25,
        ),
        (
            Put, PaSpot, 103.00, 0.99482, 0.98508, 0.07247845, 97.22, -0.25,
        ),
    ]
};

#[test]
fn test_delta_values() {
    for (i, &(ot, dt, spot, d_df, f_df, std_dev, strike, delta)) in DELTA_VALUES.iter().enumerate()
    {
        let calc = BlackDeltaCalculator::new(ot, dt, spot, d_df, f_df, std_dev).unwrap();
        let calculated = calc.delta_from_strike(strike).unwrap();
        assert!(
            (calculated - delta).abs() <= 1.0e-3,
            "{i}: delta {calculated} vs {delta}"
        );
        let calculated = calc.strike_from_delta(delta).unwrap();
        assert!(
            (calculated - strike).abs() <= 1.0e-2,
            "{i}: strike {calculated} vs {strike}"
        );
    }
}

/// `(type, strike, spot, q, r, t, vol)`; the C++ rows' expected value and tolerance
/// are unused there.
type EuropeanOptionData = (OptionType, Real, Real, Real, Real, Real, Real);

/// Domestic and foreign discount factors and the total std dev to `t`, as C++ builds
/// them: flat continuous Actual/360 curves and a constant Black vol, with expiry
/// `today + round(360 t)` days.
///
/// C++ builds the domestic curve on `qQuote` (`Handle<Quote> rHandle(qQuote)`), so
/// both curves use `q`; that is kept so the comparisons are the same.
fn market(q: Real, _r: Real, t: Real, vol: Real) -> (Real, Real, Real) {
    let tau = (t * 360.0).round() / 360.0;
    let disc_dom = (-q * tau).exp();
    let disc_for = (-q * tau).exp();
    (disc_dom, disc_for, (vol * vol * tau).sqrt())
}

#[test]
fn test_delta_price_consistency() {
    use OptionType::{Call, Put};
    let values: [EuropeanOptionData; 21] = [
        (Call, 0.9123, 1.2212, 0.0231, 0.0000, 0.25, 0.301),
        (Call, 0.9234, 1.2212, 0.0231, 0.0000, 0.35, 0.111),
        (Call, 0.9783, 1.2212, 0.0231, 0.0000, 0.45, 0.071),
        (Call, 1.0000, 1.2212, 0.0231, 0.0000, 0.55, 0.082),
        (Call, 1.1230, 1.2212, 0.0231, 0.0000, 0.65, 0.012),
        (Call, 1.2212, 1.2212, 0.0231, 0.0000, 0.75, 0.129),
        (Call, 1.3212, 1.2212, 0.0231, 0.0000, 0.85, 0.034),
        (Call, 1.3923, 1.2212, 0.0131, 0.2344, 0.95, 0.001),
        (Call, 1.3455, 1.2212, 0.0000, 0.0000, 1.00, 0.127),
        (Put, 0.9123, 1.2212, 0.0231, 0.0000, 0.25, 0.301),
        (Put, 0.9234, 1.2212, 0.0231, 0.0000, 0.35, 0.111),
        (Put, 0.9783, 1.2212, 0.0231, 0.0000, 0.45, 0.071),
        (Put, 1.0000, 1.2212, 0.0231, 0.0000, 0.55, 0.082),
        (Put, 1.1230, 1.2212, 0.0231, 0.0000, 0.65, 0.012),
        (Put, 1.2212, 1.2212, 0.0231, 0.0000, 0.75, 0.129),
        (Put, 1.3212, 1.2212, 0.0231, 0.0000, 0.85, 0.034),
        (Put, 1.3923, 1.2212, 0.0131, 0.2344, 0.95, 0.001),
        (Put, 1.3455, 1.2212, 0.0000, 0.0000, 1.00, 0.127),
        // extreme case: zero vol
        (Put, 1.3455, 1.2212, 0.0000, 0.0000, 0.50, 0.000),
        // extreme case: zero strike
        (Put, 0.0000, 1.2212, 0.0000, 0.0000, 1.50, 0.133),
        // extreme case: zero strike + zero vol (C++ data, despite the label)
        (Put, 0.0000, 1.2212, 0.0000, 0.0000, 1.00, 0.133),
    ];
    let tol = 1.0e-10;
    for (i, &(ot, strike, spot, q, r, t, vol)) in values.iter().enumerate() {
        let (disc_dom, disc_for, impl_vol) = market(q, r, t, vol);
        let mut calc =
            BlackDeltaCalculator::new(ot, DeltaType::PaSpot, spot, disc_dom, disc_for, impl_vol)
                .unwrap();

        // C++ prices a EuropeanOption with AnalyticEuropeanEngine, which is the
        // BlackCalculator on the forward, discounted with the domestic curve.
        let forward = spot * disc_for / disc_dom;
        let black = BlackCalculator::new(ot, strike, forward, impl_vol, disc_dom).unwrap();
        let npv = black.value();
        let delta = if impl_vol > 0.0 {
            black.delta(spot).unwrap()
        } else if ot == Call && forward > strike {
            1.0
        } else if ot == Put && forward < strike {
            -1.0
        } else {
            0.0
        };

        let mut expected = delta - npv / spot;
        let calculated = calc.delta_from_strike(strike).unwrap();
        assert!(
            (expected - calculated).abs() <= tol,
            "{i}: PA spot {calculated} vs {expected}"
        );

        calc.set_delta_type(DeltaType::PaFwd);
        expected /= disc_for;
        let calculated = calc.delta_from_strike(strike).unwrap();
        assert!(
            (expected - calculated).abs() <= tol,
            "{i}: PA fwd {calculated} vs {expected}"
        );

        calc.set_delta_type(DeltaType::Spot);
        let calculated = calc.delta_from_strike(strike).unwrap();
        assert!(
            (delta - calculated).abs() <= tol,
            "{i}: spot {calculated} vs {delta}"
        );
    }
}

/// Call delta minus put delta for each convention, restoring the call type.
fn delta_diff(calc: &mut BlackDeltaCalculator, dt: DeltaType, strike: Real) -> Real {
    calc.set_delta_type(dt);
    let call = calc.delta_from_strike(strike).unwrap();
    calc.set_option_type(OptionType::Put);
    let put = calc.delta_from_strike(strike).unwrap();
    calc.set_option_type(OptionType::Call);
    call - put
}

#[test]
fn test_put_call_parity() {
    use OptionType::{Call, Put};
    // Haug, "Option pricing formulas", McGraw-Hill 1998, pp. 11-16 and 24, 27
    let values: [EuropeanOptionData; 43] = [
        (Call, 65.00, 60.00, 0.00, 0.08, 0.25, 0.30),
        (Put, 95.00, 100.00, 0.05, 0.10, 0.50, 0.20),
        (Put, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28),
        (Call, 19.00, 19.00, 0.10, 0.10, 0.75, 0.28),
        (Call, 1.60, 1.56, 0.08, 0.06, 0.50, 0.12),
        (Put, 70.00, 75.00, 0.05, 0.10, 0.50, 0.35),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25),
        (Call, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35),
        (Call, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35),
        (Call, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25),
        (Put, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35),
        (Put, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35),
        (Put, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35),
        (Call, 40.00, 42.00, 0.08, 0.04, 0.75, 0.35),
    ];
    let tol = 1.0e-10;
    for (i, &(_, strike, spot, q, r, t, vol)) in values.iter().enumerate() {
        let (disc_dom, disc_for, impl_vol) = market(q, r, t, vol);
        let forward = spot * disc_for / disc_dom;
        // C++ always builds a call calculator here, whatever the row's type
        let mut calc =
            BlackDeltaCalculator::new(Call, DeltaType::Spot, spot, disc_dom, disc_for, impl_vol)
                .unwrap();
        let checks = [
            (DeltaType::Spot, disc_for),
            (DeltaType::Fwd, 1.0),
            (DeltaType::PaSpot, disc_for * strike / forward),
            (DeltaType::PaFwd, strike / forward),
        ];
        for (dt, expected) in checks {
            let calculated = delta_diff(&mut calc, dt, strike);
            assert!(
                (expected - calculated).abs() <= tol,
                "{i} {dt:?}: {calculated} vs {expected}"
            );
        }
    }
}

#[test]
fn test_atm_calcs() {
    use DeltaType::{Fwd, PaFwd, PaSpot, Spot};
    use OptionType::Call;
    let mut values = DELTA_VALUES.to_vec();
    // extreme case: zero vol, ATM forward strike
    values.push((Call, Fwd, 103.00, 0.99482, 0.98508, 0.0, 101.0013, 0.5));
    values.push((
        Call,
        Spot,
        103.00,
        0.99482,
        0.98508,
        0.0,
        101.0013,
        0.99482 * 0.5,
    ));
    let tol = 1.0e-2;
    for (i, &(_, row_dt, spot, d_df, f_df, std_dev, _, _)) in values.iter().enumerate() {
        let forward = spot * f_df / d_df;
        let mut calc = BlackDeltaCalculator::new(Call, row_dt, spot, d_df, f_df, std_dev).unwrap();
        // C++ checks the row's own convention first (its message says "spot")
        for dt in [row_dt, Fwd, PaSpot, PaFwd] {
            calc.set_delta_type(dt);
            let atm = calc.atm_strike(AtmType::AtmDeltaNeutral).unwrap();
            let call = calc.delta_from_strike(atm).unwrap();
            calc.set_option_type(OptionType::Put);
            let put = calc.delta_from_strike(atm).unwrap();
            calc.set_option_type(Call);
            assert!(
                (call + put).abs() <= tol,
                "{i} {dt:?} delta neutral: {}",
                call + put
            );
        }

        let atm_fwd = calc.atm_strike(AtmType::AtmFwd).unwrap();
        assert!(
            (atm_fwd - forward).abs() <= tol,
            "{i}: atm forward {atm_fwd} vs {forward}"
        );

        calc.set_delta_type(Fwd);
        let atm_fifty = calc.atm_strike(AtmType::AtmPutCall50).unwrap();
        let delta = calc.delta_from_strike(atm_fifty).unwrap().abs();
        assert!((delta - 0.5).abs() <= tol, "{i}: atm 0.50 delta {delta}");
    }
}
