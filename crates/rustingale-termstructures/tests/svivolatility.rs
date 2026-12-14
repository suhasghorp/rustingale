//! Port of QuantLib `test-suite/svivolatility.cpp`.

use rustingale_core::Real;
use rustingale_termstructures::volatility::{SmileSection, SviSmileSection};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month};

#[test]
fn test_svi_smile_section() {
    let forward: Real = 123.45;
    let (a, b, sigma, rho, m): (Real, Real, Real, Real, Real) =
        (-0.0666, 0.229, 0.337, 0.439, 0.193);
    let parameters = [a, b, sigma, rho, m];
    // At the log-moneyness m the total variance is a + b sigma.
    let strike = forward * m.exp();
    let expected = a + b * sigma;

    let today = Date::new(8, Month::December, 2026).unwrap();
    let sections = [
        SviSmileSection::from_time(11.0 / 365.0, forward, &parameters).unwrap(),
        SviSmileSection::from_date(
            today + 11,
            forward,
            &parameters,
            today,
            DayCounter::new(Actual365Fixed::new()),
        )
        .unwrap(),
    ];
    for section in sections {
        assert_eq!(section.atm_level(), Some(forward));
        let variance = section.variance(strike).unwrap();
        assert!(
            (variance - expected).abs() <= 1e-12 * expected,
            "{variance} against {expected}"
        );
    }
}
