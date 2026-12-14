//! Port of QuantLib `test-suite/noarbsabr.cpp`. Its `testAbsorptionMatrix`
//! checks an internal interpolator and is a unit test of
//! `rustingale-math/src/interpolations/noarb_sabr.rs`.

use rustingale_core::{OptionType, Real};
use rustingale_math::interpolations::{
    NoArbSabrSmileSection, VolatilityType as MathVolatilityType,
};
use rustingale_termstructures::volatility::smiles::SabrSmileSection;
use rustingale_termstructures::volatility::{SmileSection, VolatilityType};

#[test]
fn test_consistency_with_hagan() {
    // Parameters from Doust's paper, figure 3.
    let (tau, forward) = (1.0, 0.0488);
    let parameters = [0.026, 0.5, 0.4, -0.1];
    let sabr = SabrSmileSection::from_time(
        tau,
        forward,
        &parameters,
        0.0,
        VolatilityType::ShiftedLognormal,
    )
    .unwrap();
    let no_arb = NoArbSabrSmileSection::new(
        tau,
        forward,
        &parameters,
        0.0,
        MathVolatilityType::ShiftedLognormal,
    )
    .unwrap();

    let absorption = no_arb.model().absorption_probability();
    assert!((0.0..=1e-10).contains(&absorption), "{absorption}");

    for i in 1..1500 {
        let strike = Real::from(i) * 0.0001;
        let check = |what: &str, hagan: Real, calculated: Real, tolerance: Real| {
            assert!(
                (hagan - calculated).abs() <= tolerance,
                "{what} at {strike}: {calculated} against Hagan's {hagan}"
            );
        };
        check(
            "price",
            sabr.option_price(strike, OptionType::Call, 1.0).unwrap(),
            no_arb.option_price(strike, OptionType::Call, 1.0),
            1e-5,
        );
        check(
            "digital",
            sabr.digital_option_price(strike, OptionType::Call, 1.0, 1e-5)
                .unwrap(),
            no_arb.digital_option_price(strike, OptionType::Call, 1.0),
            1e-3,
        );
        check(
            "density",
            sabr.density(strike, 1.0, 1e-4).unwrap(),
            no_arb.density(strike, 1.0),
            1.0,
        );
    }
}
